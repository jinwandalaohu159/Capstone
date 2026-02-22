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
import datetime
from accelerate.utils import DistributedDataParallelKwargs

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from clip.dataset.roco_dataset import ROCOTextImageDataset, ROCOTextImageSentenceDataset
from clip.train.scheduler import get_warmup_linear_decay_schedule
from clip.model.pretrain.TokenLevelCLIP import TokenLevelCLIP
from clip.model.pretrain.ChineseCLIP import ChineseCLIP
from clip.model.pretrain.GLoRIA import GLoRIA
from clip.model.pretrain.LoVT import LoVT
from clip.model.pretrain.AGA import AGA
from clip.model.pretrain.TGI import TGI
from clip.model.pretrain.Simsam import TokenLevelCLIPSimSiam
from clip.model.pretrain.TokenLevelCLIP_Ablation import TokenLevelCLIPAblation
from utils.logger import setup_root_logger
from clip.train.trainer import Trainer

def main():
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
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
    
    model_path = Path("/secbasemodel/share/dev/509017/model/CN-CLIP")
    data_path = Path("/secbasemodel/share/dev/509017/projects/capstone/data/Mix")
    save_dir = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/" + datetime.datetime.now().strftime("%Y%m%d_%H%M")
    dtype = torch.float32
    
    processor = ChineseCLIPProcessor.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
    model = TokenLevelCLIPAblation.from_pretrained(base_model_path=str(model_path), dtype=dtype, local_files_only=True)
    #scale_params_names = ['global_logit_scale']
    
    dataset = ROCOTextImageDataset(
        data_path=data_path,
        processor=processor,
        limit=None,
        max_length=256,
    )

    # dataset = ROCOTextImageSentenceDataset(
    #     data_path=data_path,
    #     processor=processor,
    #     limit=None,
    #     max_length=256,
    #     sentence_max_length=16,
    # )

    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        drop_last=True,
        #collate_fn=ROCOTextImageSentenceDataset.collate_fn
    )

    backbone_lr = 1e-5
    scale_lr = 1e-4
    
    scale_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if "logit_scale" in name:
            scale_params.append(param)
        else:
            backbone_params.append(param)
    optimizer = AdamW([
        {'params': backbone_params, 'lr': backbone_lr},
        {'params': scale_params, 'lr': scale_lr, 'weight_decay': 0}
    ], weight_decay=1e-2)
    
    num_epochs = 20
    total_steps = len(dataloader) * num_epochs // accelerator.gradient_accumulation_steps
    scheduler = get_warmup_linear_decay_schedule(
        optimizer,
        total_steps=total_steps,
        warmup_steps_ratio=0.0,
        final_lr_ratio=0.01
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
        save_interval_percent=0.05,
    )
    
    if accelerator.is_main_process:
        logger.info("Starting training with Accelerate (single or multi-GPU)")

    trainer.train(num_epochs=num_epochs)

if __name__ == "__main__":
    main()
    
# export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
# accelerate launch --multi_gpu --num_processes=4 --mixed_precision=fp16 clip_train.py