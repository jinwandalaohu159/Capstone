import torch
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import logging
from tqdm import tqdm
import pandas as pd
import numpy as np
from transformers import ChineseCLIPProcessor
from typing import Optional, Callable, List
from PIL import Image
import io
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import re
from sklearn.metrics import recall_score, f1_score, roc_auc_score

os.environ["TOKENIZERS_PARALLELISM"] = "false"

project_root = Path(__file__).parent.parent.resolve()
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

def zero_shot_evaluation(model, processor, df, caption_preprocess_fn=None, batch_size=256):
    if not caption_preprocess_fn:
        caption_preprocess_fn = lambda x: x

    device = next(model.parameters()).device
    
    unique_labels = sorted(df['label'].unique().tolist()) 
    class_descriptions = [caption_preprocess_fn(label) for label in unique_labels]
    label_to_idx = {label: i for i, label in enumerate(unique_labels)}
    
    logger.info(f"Zero-shot classes: {unique_labels}")

    text_features_list = []
    for caption in tqdm(class_descriptions, desc="Encoding Text (LoVT style)"):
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
    text_feat = torch.cat(text_features_list, dim=0).to(device)

    dataset = ImageDataset(df["image"].tolist(), processor)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=8, pin_memory=True)
    
    img_feat_list = []
    for batch in tqdm(loader, desc="Zero-shot Encoding"):
        with torch.no_grad():
            feat = model.get_image_cls(batch.to(device))
            img_feat_list.append(F.normalize(feat, dim=-1).cpu())
    
    img_feat = torch.cat(img_feat_list, dim=0).to(device) # [600, d]
    sims = torch.mm(img_feat.float(), text_feat.t().float())
    
    probs = F.softmax(sims * 100, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)
    targets = np.array([label_to_idx[label] for label in df['label']])

    acc = (preds == targets).mean()
    recall = recall_score(targets, preds, average='macro')
    f1 = f1_score(targets, preds, average='macro')
    auc = roc_auc_score(targets, probs, multi_class='ovr', average='macro')

    return {
        "ACC": acc,
        "Recall": recall,
        "F1": f1,
        "AUC": auc
    }

if __name__ == "__main__":
    
    model_cls = LoVT
    model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/lovt/checkpoint_5295"
    #checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/orig_clip/final_model"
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

    # def caption_preprocess_fn(label):
    #     """
    #     将简单的疾病标签转换为详细的 X 光片影像学描述。
        
    #     Args:
    #         label (str): 疾病名称，例如 "Edema", "Pneumothorax", "Pleural Effusion"
        
    #     Returns:
    #         str: 详细的描述句子
    #     """
        
    #     description_map = {
    #         "Edema": (
    #             "Pulmonary edema, characterized by increased lung water. "
    #             "Findings include bilateral fluffy alveolar opacities (often described as 'bat wing' or 'perihilar' distribution), "
    #             "interstitial thickening (such as Kerley B lines), and possible cardiomegaly (an enlarged heart silhouette)."
    #         ),
            
    #         "Pneumothorax": (
    #             "Pneumothorax, indicating the presence of air in the pleural space. "
    #             "This is identified by a distinct, sharp white pleural line with a complete absence of lung markings (vascular branching) "
    #             "peripheral to that line, often resulting in lung collapse towards the hilum."
    #         ),
            
    #         "Pleural Effusion": (
    #             "Pleural effusion, representing fluid accumulation in the pleural cavity. "
    #             "This typically appears as a white meniscus or density at the lung periphery, "
    #             "commonly blunting the costophrenic angles (the corners where the diaphragm meets the ribs), "
    #             "and may cause obscuration of the diaphragm or lung borders."
    #         )
    #     }
        
    #     specific_description = description_map.get(label, f"findings consistent with {label}")
    #     full_caption = f"The Chest X-Ray demonstrates the imaging findings of {specific_description}"

    #     return full_caption


    def caption_preprocess_fn(label):
        """
        仿照 CheXpert 风格撰写的 NIH 核心类别描述。
        结构：[疾病定义] + [视觉特征描述] + [关键解剖征象]
        """
        description_map = {
            "Effusion": (
                "Pleural effusion at the lung bases. There is a dense white fluid level with a classic upward-curving meniscus. "
                "The costophrenic angles are completely blunted and hidden by water-density opacity. "
                "The diaphragm is obscured by lower lung fluid accumulation."
            ),
            
            "Pneumothorax": (
                "Pneumothorax at the lung periphery. There is abnormal dark lucency and a complete absence of lung markings at the chest wall. "
                "A very sharp, thin white pleural line is visible where the lung has collapsed away from the ribs. "
                "The lung edge is clearly separated by a layer of air."
            ),
            
            "Mass": (
                "Lung mass. There is a discrete, well-defined circular ball of high density. "
                "A solid round lump with extremely sharp anatomical borders, distinct from the surrounding lung tissue. "
                "A localized focal lesion resembling a dense sphere or coin."
            )
        }
        specific_description = description_map.get(label, f"findings suggestive of {label}")
        full_caption = f"The Chest X-Ray demonstrates the imaging findings of {specific_description}"
        return full_caption

    metrics = zero_shot_evaluation(
        model=model,
        processor=processor, 
        df=df, 
        caption_preprocess_fn=caption_preprocess_fn,
        batch_size=batch_size,
    )

    for k, v in metrics.items():
        logger.info(f"{k}: {v:.4f}")