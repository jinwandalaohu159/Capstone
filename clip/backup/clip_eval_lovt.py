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

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from utils.logger import setup_root_logger
from clip.model.TokenLevelCLIP import TokenLevelCLIP
from clip.model.ChineseCLIP import ChineseCLIP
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

def load_and_validate_data(
    data_path: str,
    caption_preprocess_fn: Optional[Callable[[str], str]] = None,
) -> tuple[pd.DataFrame, List[str], dict]:

    df = pd.read_parquet(data_path)
    assert "caption" in df.columns and "image" in df.columns, "Need 'caption' and 'image' columns"

    if caption_preprocess_fn:
        df["caption"] = df["caption"].apply(caption_preprocess_fn)
    else:
        df["caption"] = df["caption"].astype(str)

    unique_captions = df["caption"].drop_duplicates().tolist()
    logger.info(f"Found {len(unique_captions)} unique classes.")

    class_to_indices = {cap: [] for cap in unique_captions}
    
    for idx, row in df.iterrows():
        cap = row["caption"]
        class_to_indices[cap].append(idx)

    class_counts = {cap: len(indices) for cap, indices in class_to_indices.items()}
    logger.info("Class distribution:\n%s", "\n".join(f"  {cap}: {cnt}" for cap, cnt in class_counts.items()))

    return df, unique_captions, class_to_indices

def compute_precision_at_k(
    sim: torch.Tensor,
    class_to_indices_set: dict,
    ks: List[int]
) -> dict:
    C, N = sim.shape
    ordered_captions = list(class_to_indices_set.keys())

    results = {}
    for k in ks:
        precisions = []
        for c_idx, cap in enumerate(ordered_captions):
            _, topk_indices = torch.topk(sim[c_idx], k=min(k, N), dim=0)
            topk_indices = topk_indices.tolist()

            gt_set = class_to_indices_set[cap]
            relevant = sum(1 for idx in topk_indices if idx in gt_set)
            prec_k = relevant / min(k, N)
            precisions.append(prec_k)

        results[f"P@{k}"] = sum(precisions) / len(precisions)
    return results

class ImageEvalDataset(Dataset):
    def __init__(self, images_bytes, processor):
        self.images_bytes = images_bytes
        self.processor = processor

    def __len__(self):
        return len(self.images_bytes)

    def __getitem__(self, idx):
        img = Image.open(io.BytesIO(self.images_bytes[idx])).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"]
        return pixel_values.squeeze(0)

def get_text_embedding(unique_captions, processor, model, device, max_length=64):
    all_embeddings = []

    for caption in unique_captions:
        sentences = split_sentences(caption)
        encoded = processor(
            text=sentences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        sentence_input_ids_list = [encoded["input_ids"].to(device)]
        sentence_attention_mask_list = [encoded["attention_mask"].to(device)]
        num_sentences = [len(sentences)]
        batch = {
            "sentence_input_ids_list": sentence_input_ids_list,
            "sentence_attention_mask_list": sentence_attention_mask_list,
            "num_sentences": num_sentences
        }
        with torch.no_grad():
            text_cls = model.get_text_cls(**batch)
        all_embeddings.append(text_cls)

    return torch.cat(all_embeddings, dim=0)

def get_image_embedding(df, processor, model, batch_size, device):
    """批量获取所有图像的全局和局部特征"""
    dataset = ImageEvalDataset(df["image"].tolist(), processor)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=8, pin_memory=True)
    all_cls = []
    
    for pixel_values in tqdm(dataloader, desc="Encoding Images"):
        pixel_values = pixel_values.to(device)
        with torch.no_grad():
            img_cls = model.get_image_cls(pixel_values)
            all_cls.append(img_cls.cpu())
    return torch.cat(all_cls, dim=0)

def evaluate_zero_shot_classification(
    model_path: str,
    model_cls, 
    checkpoint_path: str,
    data_path: str,
    caption_preprocess_fn: Optional[Callable[[str], str]] = None,
    batch_size: int = 32,
    max_length: int = 64,
    ks: List[int] = [5, 10, 100],
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    model = model_cls.from_pretrained(
        base_model_path=model_path,
        checkpoint_path=checkpoint_path,
    ).to(device).eval()
    processor = ChineseCLIPProcessor.from_pretrained(model_path, use_fast=True)
            
    df, unique_captions, class_to_indices = load_and_validate_data(data_path, caption_preprocess_fn)
    logger.info(f"Total images: {len(df)}, Classes: {len(unique_captions)}")

    text_cls = get_text_embedding(unique_captions, processor, model, device)
    image_cls = get_image_embedding(df, processor, model, batch_size, device)
    
    sim_final = torch.mm(text_cls, image_cls.cuda().t()).cpu()

    class_to_indices_set = {cap: set(indices) for cap, indices in class_to_indices.items()}
    p_at_k_results = compute_precision_at_k(sim_final, class_to_indices_set, ks=[5, 10, 100])
    
    logger.info("=== Retrieval Results ===")
    for metric, value in p_at_k_results.items():
        logger.info(f"{metric}: {value:.4f}")
        
    return p_at_k_results

if __name__ == "__main__":
    
    model_cls = LoVT
    model_path = "/secbasemodel/share/dev/509017/model/CN-CLIP"
    checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/lovt/checkpoint_6354"
    #checkpoint_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/orig_clip/final_model"
    #data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/Chexpert/chexpert_3x200.parquet"
    data_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Eval/NIH/nih_3x200.parquet"
    batch_size = 256
    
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
            "Infiltration": (
                "Lung infiltration, referring to the abnormal accumulation of extravascular fluid or cells in the lung parenchyma. "
                "Findings include hazy, ill-defined patchy opacities or cotton-wool-like ground-glass densities. "
                "These shadows typically obscure the underlying pulmonary vascular markings and lack sharp anatomical borders."
            ),
            
            "Atelectasis": (
                "Atelectasis, representing a partial or complete collapse of lung tissue. "
                "This is identified by linear, plate-like, or wedge-shaped dense opacities. "
                "Key signs include evidence of lung volume loss, such as an upward shift of the hemi-diaphragm or displacement of pulmonary fissures toward the area of collapse."
            ),
            
            "Effusion": (
                "Pleural effusion, indicating an accumulation of fluid within the pleural space. "
                "This typically manifests as a homogenous, water-density opacity at the lung base. "
                "Characteristic findings include a distinct upward-curving meniscus sign and the blunting of the costophrenic angles, potentially obscuring the diaphragmatic contour."
            )
        }
        specific_description = description_map.get(label, f"findings suggestive of {label}")
        full_caption = f"The Chest X-Ray demonstrates the imaging findings of {specific_description}"
        return full_caption

    results = evaluate_zero_shot_classification(
        model_cls = model_cls,
        model_path=model_path,
        checkpoint_path=checkpoint_path,
        data_path=data_path,
        batch_size=batch_size,
        caption_preprocess_fn=caption_preprocess_fn,
    )
