# trainer.py
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, Callable, Any
from pathlib import Path
import sys
import logging

logger = logging.getLogger(__name__)
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

class Trainer:
    def __init__(
        self,
        model,
        processor,
        dataloader,
        optimizer,
        scheduler,
        accelerator,
        base_model_path,
        save_dir,
        max_grad_norm: Optional[float] = 1.0,
        save_interval_percent: float = 0.1,  # e.g., 0.1 = every 10%
        progress_callback: Optional[Callable] = None,
    ):
        self.model = model
        self.processor = processor
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_grad_norm = max_grad_norm
        self.progress_callback = progress_callback
        self.accelerator = accelerator
        self.is_main_process = accelerator.is_main_process
        self.base_model_path = base_model_path

        self.global_step = 0  # 计数参数更新次数
        self.total_steps = 0  # 总参数更新次数
        self.save_interval_percent = save_interval_percent
        self.save_every_steps = 0  # 每隔多少次参数更新保存一次

        self.save_dir = Path(save_dir)
        if self.is_main_process:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, save_path: Optional[str] = None):
        if not self.is_main_process:
            return

        save_path = Path(save_path or self.save_dir / f"checkpoint_{self.global_step}")
        save_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving model to {save_path}...")

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        
        checkpoint = {
            "epoch": getattr(self, "current_epoch", 0),
            "step": self.global_step,
            "state_dict": unwrapped_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None
        }
            
        file_path = save_path / "pytorch_model.bin"
        tmp_path = file_path.with_suffix(".tmp")
        torch.save(checkpoint, tmp_path)
        tmp_path.rename(file_path)

        self.processor.save_pretrained(save_path)

        logger.info(f"Model saved successfully to {save_path}")

    def train_step(self, batch):
        # pixel_values = batch["pixel_values"]
        # input_ids = batch["input_ids"]
        # attention_mask = batch["attention_mask"]

        with self.accelerator.accumulate(self.model):
            outputs = self.model(**batch)
            
            for key, value in outputs.items():
                 if isinstance(value, torch.Tensor) and torch.isnan(value).any():
                     logger.error(f"NaN found in {key} at step {self.global_step}")
                     return float('inf'), {"error": "NaN_found_in_output"}
            
            loss_dict = self.accelerator.unwrap_model(self.model).compute_loss(outputs)
            loss = loss_dict["loss"]
            info = {k: v.item() for k, v in loss_dict.items() if k != "loss"}

            self.accelerator.backward(loss)

        # ===== DEBUG: check unused parameters =====
        # if self.accelerator.sync_gradients:  # 只在真正反向时检查
        #     unwrapped = self.accelerator.unwrap_model(self.model)
        #     unused = []

        #     for name, param in unwrapped.named_parameters():
        #         if param.requires_grad and param.grad is None:
        #             unused.append(name)

        #     if len(unused) > 0:
        #         logger.error(f"[Step {self.global_step}] Unused parameters detected:")
        #         for n in unused:
        #             logger.error(f"  - {n}")

        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()

            unwrapped_model = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped_model, "update_target"):
                unwrapped_model.update_target()

            self.optimizer.zero_grad()
            self.global_step += 1

        return loss.item(), info

    def train_epoch(self, epoch: int, num_epochs: int):
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(
            self.dataloader,
            desc=f"Epoch {epoch + 1}/{num_epochs}",
            leave=True,
            disable=not self.is_main_process,
        )

        for step, batch in enumerate(progress_bar):
            loss, info = self.train_step(batch)
            total_loss += loss

            if (
                self.is_main_process
                and self.save_every_steps > 0
                and self.global_step >= self.save_every_steps  # global_step 从 1 开始，所以 >= 是对的
                and self.global_step % self.save_every_steps == 0
                and self.global_step <= self.total_steps # 这个条件现在也一致了
            ):
                self.save_checkpoint()

            current_lr = self.optimizer.param_groups[0]["lr"]
            progress_bar.set_postfix({
                "Loss": f"{loss:.4f}",
                "LR": f"{current_lr:.2e}",
                "Step": self.global_step # 显示的是参数更新次数
            })

            if self.is_main_process:
                logger.info(f"Epoch {epoch+1}, Step {self.global_step}, Loss: {loss:.4f}, LR: {current_lr:.2e}, Info: {info}")

            if self.progress_callback:
                # 如果回调函数期望的是参数更新步数，这里传递 self.global_step
                self.progress_callback(step, loss, current_lr) # 保持原有传递，如果需要可以改为 self.global_step

        avg_loss = total_loss / len(self.dataloader)
        if self.is_main_process:
            logger.info(f"✅ Epoch {epoch+1} finished. Average Loss: {avg_loss:.4f}")
        return avg_loss

    def train(self, num_epochs: int):
        # total_steps 是总的参数更新次数
        self.total_steps = len(self.dataloader) * num_epochs // self.accelerator.gradient_accumulation_steps
        logger.info(f"Total steps (param updates): {self.total_steps}, gradient accumulation steps: {self.accelerator.gradient_accumulation_steps}")
        # save_every_steps 是每隔多少次参数更新保存一次
        self.save_every_steps = max(1, int(self.total_steps * self.save_interval_percent))
        logger.info(f"Total steps (param updates): {self.total_steps}, saving every {self.save_every_steps} steps ({self.save_interval_percent * 100:.1f}%)")

        for epoch in range(num_epochs):
            self.train_epoch(epoch, num_epochs)

        if self.is_main_process:
            final_path = self.save_dir / "final_model"
            self.save_checkpoint(save_path=final_path)
