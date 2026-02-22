# main.py
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from transformers import ChineseCLIPProcessor
from torch.optim import AdamW
import sys
import logging
from accelerate import Accelerator
from accelerate.utils import set_seed
import gc
from accelerate.utils import DistributedDataParallelKwargs

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from clip.dataset.sft_dataset import SFTDataset
from clip.train.scheduler import get_warmup_linear_decay_schedule
from clip.model.pretrain.TokenLevelCLIP import TokenLevelCLIP
from utils.logger import setup_root_logger
from clip.train.trainer import Trainer
from clip.model.sft.classification import CLIPClassification


def run_experiment(data_size: int, token_level: int):
    """
    单次实验运行函数
    """
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision="fp16",    
        gradient_accumulation_steps=1, 
        log_with=None,        
        kwargs_handlers=[ddp_kwargs]      
    )
    set_seed(666)
    
    if accelerator.is_main_process:
        setup_root_logger(level=logging.INFO, use_file=True, use_console=False)
    logger = logging.getLogger(__name__)

    model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    exp_name = f"nih_{int(data_size/20)}_{token_level}"
    save_dir = f"/secbasemodel/share/dev/509017/projects/capstone/output/sft/{exp_name}"
    data_path = f"/secbasemodel/share/dev/509017/projects/capstone/data/SFT/NIH/nih_3x{data_size}.parquet"
    ckpt_step = "4942" 
    checkpoint_path = f"/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/token_level_{token_level}/checkpoint_{ckpt_step}"
    
    dtype = torch.float32

    if accelerator.is_main_process:
        logger.info(f"🚀 [START] Experiment: {exp_name}")
        logger.info(f"📁 Data: {data_path}")
        logger.info(f"🗂️ Checkpoint: {checkpoint_path}")
        logger.info(f"💾 Save Dir: {save_dir}")

    processor = ChineseCLIPProcessor.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
    
    pretrained_model = TokenLevelCLIP.from_pretrained(
        base_model_path=model_path, 
        checkpoint_path=checkpoint_path, 
        dtype=dtype, 
        local_files_only=True
    )
    model = CLIPClassification(pretrained_model, num_classes=3, freeze_backbone=False)
    
    dataset = SFTDataset(data_path=data_path, processor=processor)
        
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        drop_last=True,
    )
        
    optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)
    
    num_epochs = 5
    total_steps = len(dataloader) * num_epochs // accelerator.gradient_accumulation_steps
    scheduler = get_warmup_linear_decay_schedule(
        optimizer,
        total_steps=total_steps,
        warmup_steps_ratio=0.0,
        final_lr_ratio=0.1
    )
    
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    trainer = Trainer(
        model=model,
        processor=processor,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        accelerator=accelerator,
        max_grad_norm=0.2,
        base_model_path=str(model_path),
        save_dir=save_dir,
        save_interval_percent=0.2,
    )

    trainer.train(num_epochs=num_epochs)
    
    if accelerator.is_main_process:
        logger.info(f"[DONE] Experiment {exp_name} finished successfully.\n" + "="*50)


    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    accelerator.free_memory()
    del model, pretrained_model, unwrapped_model
    del optimizer, scheduler, dataloader, dataset, trainer, processor
    del accelerator
    
    gc.collect()
    torch.cuda.empty_cache()


def main():
    data_sizes = [200, 600, 2000]
    token_levels = [2, 3, 4, 5]
    
    total_experiments = len(data_sizes) * len(token_levels)
    current_exp = 1
    
    print(f"Total experiments to run: {total_experiments}")
    
    for size in data_sizes:
        for level in token_levels:
            print(f"\n[{current_exp}/{total_experiments}] Preparing to run size=3x{size}, token_level={level} ...")
            try:
                run_experiment(data_size=size, token_level=level)
            except Exception as e:
                print(f"❌ [ERROR] Experiment Chexpert_{size}_{level} failed: {e}")
                pass 
            current_exp += 1

if __name__ == "__main__":
    main()

# def main():
#     ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
#     accelerator = Accelerator(
#         mixed_precision="fp16",    
#         gradient_accumulation_steps=1, 
#         log_with=None,        
#         kwargs_handlers=[ddp_kwargs]      
#     )
#     set_seed(666)
    
#     if accelerator.is_main_process:
#         setup_root_logger(level=logging.INFO, use_file=True, use_console=False)
#     logger = logging.getLogger(__name__)

#     model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
#     save_dir = "/secbasemodel/share/dev/509017/projects/capstone/output/sft/" + datetime.datetime.now().strftime("%Y%m%d_%H%M")

#     checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/token_level_3/checkpoint_6001"
#     data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/SFT/Chexpert/chexpert_3x2000.parquet"
#     dtype = torch.float32

#     processor = ChineseCLIPProcessor.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
#     pretrained_model = TokenLevelCLIP.from_pretrained(base_model_path=model_path, checkpoint_path=checkpoint_path, dtype=dtype, local_files_only=True)
#     model = CLIPClassification(pretrained_model, num_classes=3, freeze_backbone=False)
    
#     dataset = SFTDataset(
#         data_path=data_path,
#         processor=processor,
#     )
        
#     dataloader = DataLoader(
#         dataset,
#         batch_size=32,
#         shuffle=True,
#         num_workers=4,
#         pin_memory=True,
#         prefetch_factor=4,
#         drop_last=True,
#     )
        
#     optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)
    
#     num_epochs = 5
#     total_steps = len(dataloader) * num_epochs // accelerator.gradient_accumulation_steps
#     scheduler = get_warmup_linear_decay_schedule(
#         optimizer,
#         total_steps=total_steps,
#         warmup_steps_ratio=0.0,
#         final_lr_ratio=0.01
#     )

#     model, optimizer, dataloader, scheduler = accelerator.prepare(
#         model, optimizer, dataloader, scheduler
#     )

#     trainer = Trainer(
#         model=model,
#         processor=processor,
#         dataloader=dataloader,
#         optimizer=optimizer,
#         scheduler=scheduler,
#         accelerator=accelerator,
#         max_grad_norm=0.2,
#         base_model_path=str(model_path),
#         save_dir=save_dir,
#         save_interval_percent=0.2,
#     )

#     if accelerator.is_main_process:
#         logger.info("Starting training with Accelerate (single or multi-GPU)")

#     trainer.train(num_epochs=num_epochs)

# if __name__ == "__main__":
#     main()
    
# export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
# accelerate launch --multi_gpu --num_processes=4 --mixed_precision=fp16 sft_train.py