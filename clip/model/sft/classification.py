import torch.nn as nn
import torch
from pathlib import Path
import sys
project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))
from clip.model.pretrain.TokenLevelCLIP import TokenLevelCLIP

class CLIPClassification(nn.Module):
    def __init__(self, pretrained_clip_model, num_classes: int, freeze_backbone: bool = False):
        """
        基于预训练 TokenLevelCLIP 的下游分类器

        Args:
            pretrained_clip_model: 已经加载好权重的 TokenLevelCLIP 实例
            num_classes: 分类别的数量 (比如本次任务为 3)
            freeze_backbone: 是否冻结 CLIP 视觉编码器，开启则进行 Linear Probing，关闭则为全量微调
        
        """
        super().__init__()
        
        self.clip_model = pretrained_clip_model
        self.num_classes = num_classes
          
        if hasattr(self.clip_model.visual_projection, 'out_features'):
            embed_dim = self.clip_model.visual_projection.out_features
        else:
            embed_dim = self.clip_model.embed_dim 

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes)
        )
        
        nn.init.kaiming_normal_(self.classifier[0].weight, nonlinearity='relu')
        nn.init.constant_(self.classifier[0].bias, 0)
        nn.init.xavier_uniform_(self.classifier[2].weight)
        nn.init.constant_(self.classifier[2].bias, 0)
        
        if freeze_backbone:
            self._freeze_encoder()

    def _freeze_encoder(self):
        """冻结 backbone 参数，只训练分类头"""
        for param in self.clip_model.parameters():
            param.requires_grad = False
        print("CLIP Backbone is frozen. Only the linear classifier will be updated.")

    def forward(self, pixel_values: torch.Tensor, labels):
        image_global = self.clip_model.get_image_cls(pixel_values)
        logits = self.classifier(image_global)
        outputs = {"logits": logits, "labels": labels}
        return outputs

    def compute_loss(self, outputs):

        logits = outputs.get("logits")
        labels = outputs.get("labels")
        
        if logits is None or labels is None:
            raise ValueError("compute_loss requires both 'logits' and 'labels' in the outputs dictionary.")
          
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits, labels)
        return {"loss": loss}


    @classmethod
    def from_checkpoint(
        cls, 
        base_model_path: str, 
        sft_checkpoint_path: str, 
        num_classes: int, 
        freeze_backbone: bool = False,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu"
    ):
        """
        统一加载入口：从 SFT 训练保存的 checkpoint 中恢复完整模型（包含骨干网络与分类头）
        
        Args:
            base_model_path: 原始中文 CLIP 权重路径 (用于初始化网络结构)
            sft_checkpoint_path: SFT Trainer 导出的 pytorch_model.bin 路径
            num_classes: 分类数
            freeze_backbone: 是否冻结骨干网络 (推理评估时设为 False 即可)
            dtype: 模型加载精度
            device: 目标设备 ("cpu" 或 "cuda")
        """
        print(f"[{cls.__name__}] 1. 初始化模型架构基于: {base_model_path}")
        pretrained_model = TokenLevelCLIP.from_pretrained(
            base_model_path=base_model_path, 
            dtype=dtype
        )
        
        model = cls(
            pretrained_clip_model=pretrained_model, 
            num_classes=num_classes, 
            freeze_backbone=freeze_backbone
        )
        
        print(f"[{cls.__name__}] 2. 正在加载 SFT 权重: {sft_checkpoint_path}")
        ckpt_file = Path(sft_checkpoint_path)
        if ckpt_file.is_dir():
            ckpt_file = ckpt_file / "pytorch_model.bin"
            
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint 文件不存在: {ckpt_file}")
            
        checkpoint = torch.load(ckpt_file, map_location="cpu")
        
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            step = checkpoint.get("step", "未知")
            print(f"[{cls.__name__}] 提取到 state_dict, 训练步数 (Step): {step}")
        else:
            state_dict = checkpoint
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
        if missing_keys:
            print(f"⚠️ 警告: 缺少以下权重: {missing_keys}")
        if unexpected_keys:
            print(f"⚠️ 警告: 多出以下权重: {unexpected_keys}")
        print(f"✅ 模型加载成功！已移动至 {device} 并开启 eval 模式。")
        model = model.to(device)
        model.eval()
        
        return model