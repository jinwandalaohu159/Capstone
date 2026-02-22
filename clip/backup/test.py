from PIL import Image
import sys
from pathlib import Path
import requests
import torch
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

# 设置路径
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

# 加载本地模型
# model_path = project_root / "data" / "model" / "ChineseCLIP_Base"
model_path = "/secbasemodel/share/dev/509017/projects/capstone/output/pretrained/20260105_1039/checkpoint_116"
model = ChineseCLIPModel.from_pretrained(str(model_path), local_files_only=True)
processor = ChineseCLIPProcessor.from_pretrained(str(model_path), local_files_only=True, use_fast=True)

# 下载测试图像
url = "https://clip-cn-beijing.oss-cn-beijing.aliyuncs.com/pokemon.jpeg"
image = Image.open(requests.get(url, stream=True).raw).convert("RGB")

# 定义候选文本：英文 vs 中文
texts_en = ["Squirtle", "Bulbasaur", "Charmander", "Pikachu"]
texts_zh = ["杰尼龟", "妙蛙种子", "小火龙", "皮卡丘"]

print("🔍 测试 Chinese-CLIP 对英文和中文标签的理解能力\n")

# --- 方法 1：使用 logits_per_image（推荐，自动处理归一化和温度）---
inputs = processor(text=texts_en + texts_zh, images=image, return_tensors="pt", padding=True)
outputs = model(**inputs)
logits_per_image = outputs.logits_per_image  # shape: [1, 8]
probs = logits_per_image.softmax(dim=1).squeeze(0)  # shape: [8]

# 分离英文和中文结果
probs_en = probs[:4]
probs_zh = probs[4:]

# 打印结果
print("🔤 英文标签预测结果:")
for text, prob in zip(texts_en, probs_en):
    print(f"  {text:<12}: {prob:.4f} ({prob*100:.1f}%)")

print("\n🇨🇳 中文标签预测结果:")
for text, prob in zip(texts_zh, probs_zh):
    print(f"  {text:<12}: {prob:.4f} ({prob*100:.1f}%)")

# 找出最高概率的类别
all_texts = texts_en + texts_zh
best_idx = probs.argmax().item()
print(f"\n🏆 最可能的类别: '{all_texts[best_idx]}' (概率: {probs[best_idx]:.4f})")

# --- 可选：验证手动计算是否一致（应基本一致）---
print("\n" + "="*50)
print("🧪 验证：手动计算余弦相似度（应与 logits_per_image 接近）")

# 图像特征
img_inputs = processor(images=image, return_tensors="pt")
img_feats = model.get_image_features(**img_inputs)
img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)

# 文本特征（英文）
txt_inputs = processor(text=texts_en, padding=True, return_tensors="pt")
txt_feats = model.get_text_features(**txt_inputs)
txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)

# 余弦相似度 = 点积（因已归一化）
similarity = (img_feats @ txt_feats.T).squeeze(0)  # shape: [4]
manual_probs = (similarity * model.logit_scale.exp()).softmax(dim=0)

print("英文标签 - 手动计算概率 vs 模型输出:")
for text, manual_p, model_p in zip(texts_en, manual_probs, probs_en):
    print(f"  {text:<12}: 手动={manual_p:.4f}, 模型={model_p:.4f}")