import torch
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import logging
from tqdm import tqdm
import pandas as pd
from transformers import ChineseCLIPProcessor
from typing import Optional, Callable, List
from PIL import Image
import io
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import re
os.environ["TOKENIZERS_PARALLELISM"] = "false"

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

from utils.logger import setup_root_logger
from clip.model.LoVT import LoVT

logger = setup_root_logger(level=logging.INFO, use_file=True, use_console=True)

def split_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?;])\s+', text.strip())
    sentences = [
        s.strip()
        for s in sentences
        if len(s.strip()) > 0
    ]
    return sentences if sentences else [text.strip()]

class ImageDataset(Dataset):
    def __init__(self, images_bytes, processor):
        self.images_bytes = images_bytes
        self.processor = processor

    def __len__(self):
        return len(self.images_bytes)

    def __getitem__(self, idx):
        img = Image.open(io.BytesIO(self.images_bytes[idx])).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)

def evaluation(model, processor, df, ks=[5, 10, 100], batch_size=128):
    device = next(model.parameters()).device
    
    all_captions = df['caption'].tolist()
    text_features_list = []
    for caption in tqdm(all_captions, desc="Encoding Text (LoVT style)"):
        sentences = split_sentences(caption)
        
        encoded = processor(
            text=sentences,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(device)
        
        batch_text = {
            "sentence_input_ids_list": [encoded["input_ids"]],
            "sentence_attention_mask_list": [encoded["attention_mask"]],
            "num_sentences": [len(sentences)]
        }
        
        with torch.no_grad():
            t_feat = model.get_text_cls(**batch_text)
            text_features_list.append(F.normalize(t_feat, dim=-1).cpu())
    text_features = torch.cat(text_features_list, dim=0) # [1000, d]

    dataset = ImageDataset(df["image"].tolist(), processor)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=8, pin_memory=True)
    image_features_list = []
    for batch in tqdm(loader, desc="Encoding Images"):
        with torch.no_grad():
            img_feat = model.get_image_cls(batch.to(device))
            image_features_list.append(F.normalize(img_feat, dim=-1).cpu())
    image_features = torch.cat(image_features_list, dim=0) # [1000, d]

    sim_matrix = torch.mm(image_features, text_features.t()).to(device) 
    gt_labels = df['label'].values # numpy array [1000]
    results = {}

    def compute_direction_metrics(sims, query_labels, gallery_labels, prefix):
        metrics = {}
        
        max_k = max(ks)
        _, topk_indices = torch.topk(sims, k=max_k, dim=1)
        topk_indices = topk_indices.cpu().numpy()

        for k in ks:
            retrieved_labels = gallery_labels[topk_indices[:, :k]]
            correct_mask = (retrieved_labels == query_labels.reshape(-1, 1))
            metrics[f"{prefix}_P@{k}"] = correct_mask.mean()
            
        return metrics

    results.update(compute_direction_metrics(sim_matrix, gt_labels, gt_labels, prefix="I2T"))
    results.update(compute_direction_metrics(sim_matrix.t(), gt_labels, gt_labels, prefix="T2I"))

    return results


if __name__ == "__main__":
    
    model_cls = LoVT
    model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/lovt/checkpoint_3177"
    #data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/Chexpert/chexpert_3x200_long.parquet"
    data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/NIH/nih_3x200_long.parquet"
    batch_size = 256
    
    dtype = torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(data_path)
    model = model_cls.from_pretrained(
        base_model_path=model_path,
        checkpoint_path=checkpoint_path,
    ).to(device).eval().to(dtype)
    processor = ChineseCLIPProcessor.from_pretrained(model_path, use_fast=True)

    metrics = evaluation(
        model=model, 
        processor=processor, 
        df=df, 
        ks=[5, 10, 100],
        batch_size=batch_size,
    )

    for k, v in metrics.items():
        num_k = int(k.split("@")[1])
        total_nums = num_k * len(df)
        logger.info(f"Result {k}: {v:.4f}, ={round(v * total_nums)}/{total_nums}")