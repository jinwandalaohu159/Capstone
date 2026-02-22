import torch
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import sys
import logging
from tqdm import tqdm
import pandas as pd
import numpy as np
from transformers import ChineseCLIPProcessor
from PIL import Image
import io
import torch.nn.functional as F
import os
import gc
from sklearn.metrics import recall_score, f1_score, roc_auc_score

os.environ["TOKENIZERS_PARALLELISM"] = "false"

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

from utils.logger import setup_root_logger
from clip.dataset.sft_dataset import SFTDataset
from clip.model.pretrain.TokenLevelCLIP import TokenLevelCLIP
from clip.model.sft.classification import CLIPClassification

logger = setup_root_logger(level=logging.INFO, use_console=True)

def sft_evaluation(model, dataloader, num_classes):
    """
    SFT 模型的纯视觉前向评估
    """
    device = next(model.parameters()).device
    model.eval()
    
    all_probs = []
    all_targets = []
    
    logger.info("Starting SFT Evaluation...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].numpy() 
            outputs = model(pixel_values=pixel_values, labels=labels)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(labels)
            
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.array(all_targets)
    preds = np.argmax(all_probs, axis=1)

    acc = (preds == all_targets).mean()
    recall = recall_score(all_targets, preds, average='macro', zero_division=0)
    f1 = f1_score(all_targets, preds, average='macro', zero_division=0)
    
    present_classes = np.unique(all_targets)
    if len(present_classes) == num_classes:
        auc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='macro')
    else:
        logger.warning("Not all classes are present in the evaluation set. AUC calculation might be partial.")
        # 提取存在的类的概率和 target 转换为 one-hot 计算
        auc = -1.0 # 占位，可根据需求实现二值化 AUC

    return {
        "ACC": acc,
        "Recall": recall,
        "F1": f1,
        "AUC": auc if auc != -1.0 else "N/A"
    }

if __name__ == "__main__":
    
    base_model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    sft_base_dir = Path("/secbasemodel/share/dev/509017/projects/capstone/output/sft/nih")
    data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/NIH/nih_3x200_long.parquet"
    batch_size = 256
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = 3
    
    logger.info("Loading Processor and Dataloader (Only once)...")
    processor = ChineseCLIPProcessor.from_pretrained(base_model_path, use_fast=True)
    eval_dataset = SFTDataset(data_path, processor)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, num_workers=8, pin_memory=True)

    results_summary = {}
    logger.info(f"Scanning directory: {sft_base_dir}")
    for exp_folder in sorted(sft_base_dir.iterdir()):
        if not exp_folder.is_dir():
            continue
        sft_ckpt_path = exp_folder / "final_model"
        
        if not sft_ckpt_path.exists():
            continue            
        exp_name = exp_folder.name
        try:
            model = CLIPClassification.from_checkpoint(
                base_model_path=base_model_path,
                sft_checkpoint_path=str(sft_ckpt_path),
                num_classes=num_classes,
                device=device
            )

            metrics = sft_evaluation(model, eval_loader, num_classes=num_classes)
            results_summary[exp_name] = metrics
                    
        except Exception as e:
            logger.error(f"❌ Error evaluating model {exp_name}: {e}")
            
        finally:
            if 'model' in locals():
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for exp_name, metrics in results_summary.items():
        acc = f"{metrics.get('ACC', 0):.4f}" if isinstance(metrics.get('ACC'), float) else str(metrics.get('ACC', 'N/A'))
        auc = f"{metrics.get('AUC', 0):.4f}" if isinstance(metrics.get('AUC'), float) else str(metrics.get('AUC', 'N/A'))
        f1  = f"{metrics.get('F1', 0):.4f}"  if isinstance(metrics.get('F1'), float)  else str(metrics.get('F1', 'N/A'))
        rec = f"{metrics.get('Recall', 0):.4f}" if isinstance(metrics.get('Recall'), float) else str(metrics.get('Recall', 'N/A'))
        
        logger.info(f"{exp_name}: ACC: {acc}, AUC: {auc}, F1: {f1}, Recall: {rec}")


    # base_model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    # sft_ckpt_path = "/secbasemodel/share/dev/509017/projects/capstone/output/sft/20260221_1743/final_model"
    # #data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/NIH/nih_3x200_long.parquet"
    # data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/Chexpert/chexpert_3x200_long.parquet"
    # batch_size = 256
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # num_classes = 3
    
    # logger.info("Loading Base Model & SFT Weights...")
    # processor = ChineseCLIPProcessor.from_pretrained(base_model_path, use_fast=True)
                      
    # model = CLIPClassification.from_checkpoint(
    #     base_model_path=base_model_path,
    #     sft_checkpoint_path=sft_ckpt_path,
    #     num_classes=num_classes,
    #     device=device
    # )

    # eval_dataset = SFTDataset(data_path, processor)
    # eval_loader = DataLoader(eval_dataset, batch_size=batch_size, num_workers=8, pin_memory=True)

    # metrics = sft_evaluation(model, eval_loader, num_classes=num_classes)

    # for k, v in metrics.items():
    #     if isinstance(v, float):
    #         logger.info(f"{k}: {v:.4f}")
    #     else:
    #         logger.info(f"{k}: {v}")