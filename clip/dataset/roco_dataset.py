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
import re
from typing import List, Any
import torch
project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from utils.read_par import read_parquet
logger = logging.getLogger(__name__)

class ROCOTextImageDataset(Dataset):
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

        if isinstance(row['image'], dict) and 'bytes' in row['image']:
            image_bytes = row['image']['bytes']
        elif isinstance(row['image'], bytes):
            image_bytes = row['image']
        else:
            raise ValueError(f"Unexpected format for 'image': {type(row['image'])}. Expected a dict with 'bytes' key or bytes object.")

        caption = row['caption']          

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


class ROCOTextImageSentenceDataset(ROCOTextImageDataset):
    """
    Extends ROCOTextImageDataset to additionally return sentence-level tokenized captions.
    Sentences are split by [.!?;] and filtered to keep only those with >=5 characters.
    No fixed number of sentences — variable-length list per sample.
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        processor=None,
        limit: Optional[int] = None,
        max_length: int = 192,
        percentile: float = 0.9,
        sentence_max_length: Optional[int] = None,
    ):
        super().__init__(data_path, processor, limit, max_length, percentile)
        if self.processor is None:
            raise ValueError("Processor must be provided for sentence tokenization.")
        self.sentence_max_length = sentence_max_length or (max_length // 16)  # heuristic

    def split_sentences(self, text: str) -> List[str]:
        # Split on sentence-ending punctuation + whitespace
        sentences = re.split(r"[.;?!]\s+", text.strip())
        # Keep only non-empty sentences with at least 5 chars
        sentences = [s.strip() for s in sentences if len(s.strip()) >= 5]
        return sentences if sentences else ["No description available."]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- Load image bytes ---
        if isinstance(row['image'], dict) and 'bytes' in row['image']:
            image_bytes = row['image']['bytes']
        elif isinstance(row['image'], bytes):
            image_bytes = row['image']
        else:
            raise ValueError(f"Unexpected format for 'image': {type(row['image'])}")

        # --- Load caption ---
        caption = row['caption']
        if pd.isna(caption) or not str(caption).strip():
            caption = "No description available."

        # --- Process global CLIP input ---
        image_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        global_inputs = self.processor(
            images=image_rgb,
            text=caption,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )

        # --- Split into sentences and tokenize each ---
        sentences = self.split_sentences(caption)
        sentence_tokens = self.processor.tokenizer(
            sentences,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.sentence_max_length,
            add_special_tokens=True,
        )
        # Each is (num_sentences, sentence_max_length)

        return {
            "pixel_values": global_inputs.pixel_values.squeeze(0),
            "sentence_input_ids": sentence_tokens.input_ids,      # (N, L_s)
            "sentence_attention_mask": sentence_tokens.attention_mask,  # (N, L_s)
            "num_sentences": len(sentences),  # optional: useful for masking or debugging
        }

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        """
        Collate function for ROCOTextImageSentenceDataset.
        - Stacks fixed-size tensors (global CLIP inputs).
        - Keeps sentence-level fields as list of tensors (variable number of sentences per sample).
        """
        pixel_values = torch.stack([item["pixel_values"] for item in batch])
        num_sentences = [item["num_sentences"] for item in batch]

        sentence_input_ids = [item["sentence_input_ids"] for item in batch]
        sentence_attention_mask = [item["sentence_attention_mask"] for item in batch]

        return {
            "pixel_values": pixel_values,
            "sentence_input_ids": sentence_input_ids,
            "sentence_attention_mask": sentence_attention_mask,
            "num_sentences": num_sentences,
        }