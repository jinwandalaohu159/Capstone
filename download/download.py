from transformers import ChineseCLIPModel, ChineseCLIPProcessor
from pathlib import Path

script_dir = Path(__file__).parent.parent.resolve()

local_model_dir = script_dir / "model"

print("正在下载模型到本地目录:", local_model_dir)

model = ChineseCLIPModel.from_pretrained(
    "OFA-Sys/chinese-clip-vit-base-patch16",
    cache_dir=str(local_model_dir),  # from_pretrained 需要字符串路径
    force_download=False,
    local_files_only=False
)

processor = ChineseCLIPProcessor.from_pretrained(
    "OFA-Sys/chinese-clip-vit-base-patch16",
    cache_dir=str(local_model_dir),
    force_download=False,
    local_files_only=False
)

print("✅ 模型已成功下载到:", local_model_dir)