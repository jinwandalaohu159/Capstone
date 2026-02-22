import io
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class SFTDataset(Dataset):
    def __init__(self, data_path: str, processor):
        """
        用于分类任务监督微调(SFT)的数据集类
        Args:
            parquet_path: parquet 数据集文件路径
            processor: Hugging Face 的 Processor (如 ChineseCLIPProcessor)
        """
        super().__init__()
        # 读取数据
        self.df = pd.read_parquet(data_path)
        
        # 保存 processor
        self.processor = processor
        
        # 建立标签映射字典
        self.labels = sorted(self.df['label'].unique().tolist())
        self.label2id = {label: idx for idx, label in enumerate(self.labels)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        
        print(f"Loaded dataset with {len(self.df)} samples.")
        print(f"Class mapping: {self.label2id}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. 解析图像
        img_bytes = row['image']
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        except Exception as e:
            raise ValueError(f"Error loading image at index {idx}: {e}")
            
        # 2. 使用 processor 处理图像
        # processor(images=image, return_tensors="pt") 默认返回的 pixel_values 形状是 [1, C, H, W]
        # dataset 的单样本提取需要去掉 batch 维度，因此使用 .squeeze(0) 变成 [C, H, W]
        pixel_values = self.processor(images=image, return_tensors="pt")['pixel_values'].squeeze(0)
        
        # 3. 解析标签
        label_id = self.label2id[row['label']]
        
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(label_id, dtype=torch.long)
        }