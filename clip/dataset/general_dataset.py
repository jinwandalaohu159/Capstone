import io
from pathlib import Path
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from typing import Optional, Union
import pandas as pd
import sys
import logging
import os
project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from utils.read_par import read_parquet
logger = logging.getLogger(__name__)

class GeneralTextImageDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        processor=None,
        limit: Optional[int] = None,
        max_length: int = 192,
        percentile: float = 0.9
    ):
        """
        ROCO Dataset for image-caption pairs.

        Args:
            parquet_path (str or Path): 
                Path to a .parquet file OR a directory containing .parquet files.
            processor (ChineseCLIPProcessor, optional): 
                If provided, returns processed tensors; otherwise returns (PIL.Image, str).
            limit (int, optional): Load only the first N samples.
            max_length (int): Max token length for text (only used if processor is provided).
        """
        self.data_path = Path(data_path)
        self.df = read_parquet(self.data_path, limit=limit)
        print(f"Loaded {len(self.df)} samples from {self.data_path}")
        required_cols = {'image', 'caption'}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"Missing required columns: {required_cols - set(self.df.columns)}")
        
        self.processor = processor
        self.max_length = max_length
        self.percent_length = self.get_caption_length_percentile(percentile)
        logger.info(f"Max {100 * percentile:.2f}% caption length: {self.percent_length}")

    def get_caption_length_percentile(self, percentile: float = 0.9) -> int:
        captions = self.df["caption"].fillna("No description available.").astype(str).tolist()
        lengths = []
        for cap in captions:
            tokens = self.processor.tokenizer(cap, return_tensors="pt", add_special_tokens=True).input_ids
            lengths.append(tokens.shape[1])
        length_at_percentile = int(np.percentile(lengths, percentile * 100))
        return length_at_percentile

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_bytes = row['image']['bytes']  # 假设结构同 CheXpert（嵌套 bytes）
        caption = row['caption']             # 直接是字符串

        if pd.isna(caption) or caption.strip() == "":
            caption = "No description available."

        if self.processor is not None:
            image_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            inputs = self.processor(
                images=image_rgb,
                text=caption,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )
            return {
                "pixel_values": inputs.pixel_values.squeeze(0),
                "input_ids": inputs.input_ids.squeeze(0),
                "attention_mask": inputs.attention_mask.squeeze(0),
            }
        else:
            image_l = Image.open(io.BytesIO(image_bytes)).convert("L")
            return image_l, caption