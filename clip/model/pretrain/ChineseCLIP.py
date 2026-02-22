import torch
from transformers import ChineseCLIPModel
import torch.nn as nn
from pathlib import Path
import sys
import torch.nn.functional as F

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

class ChineseCLIP(nn.Module):
    """
    一个简单的包装器，用于直接使用原始 ChineseCLIPModel，
    并提供与 TokenLevelChineseCLIP 类似的接口（主要是 forward 方法的输入），
    以便与现有的 Trainer 兼容。
    """
    def __init__(self, model, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = model.visual_projection
        self.text_projection = model.text_projection
        self.global_logit_scale = nn.Parameter(torch.tensor(4.0), requires_grad=True)

    def forward(self, pixel_values, input_ids, attention_mask, return_loss=True):
        text_global = self.get_text_cls(input_ids, attention_mask)
        image_global = self.get_image_cls(pixel_values)
        outputs = {
            "logit_scale" : self.global_logit_scale,
            "image_global": image_global,
            "text_global": text_global
        }
        return outputs

    def get_image_cls(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        image_cls = vision_outputs.pooler_output
        image_global = self.visual_projection(image_cls)
        image_global = F.normalize(image_global, dim=-1)
        return image_global
    
    def get_text_cls(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_cls = text_outputs.last_hidden_state[:, 0, :]
        text_global = self.text_projection(text_cls)
        text_global = F.normalize(text_global, dim=-1)
        return text_global

    def compute_loss(self, outputs):
        """
        标准 CLIP 对比损失（对称 InfoNCE）。
        
        Args:
            outputs (dict or tuple): 
                如果是 tuple: (projected_text, projected_image, logit_scale)
                如果是 dict: 必须包含 'projected_text', 'projected_image', 'logit_scale'
        
        Returns:
            dict: {"total_loss": tensor, "loss_i2t": ..., "loss_t2i": ...}
        """
        if isinstance(outputs, dict):
            text_feat = outputs["text_global"]
            image_feat = outputs["image_global"]
            logit_scale = outputs["logit_scale"]
        else:
            text_feat = outputs[0]
            image_feat = outputs[1]
            logit_scale = outputs[2]

        text_feat = F.normalize(text_feat, dim=-1)
        image_feat = F.normalize(image_feat, dim=-1)

        logits_per_image = logit_scale * image_feat @ text_feat.t()   # [B, B]
        logits_per_text = logits_per_image.t()                        # [B, B]
        
        batch_size = image_feat.size(0)
        labels = torch.arange(batch_size, device=image_feat.device, dtype=torch.long)

        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text, labels)
        total_loss = (loss_i2t + loss_t2i) / 2.0

        return {
            "loss": total_loss,
            "loss_i2t": loss_i2t.clone().detach(),
            "loss_t2i": loss_t2i.clone().detach(),
            "logit_scale": logit_scale.clone().detach()
        }

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        checkpoint_path: str = None,
        dtype: torch.dtype = torch.float16,
        **kwargs
    ):
        """
        统一加载入口：
        1. base_model_path: 必须提供，用于初始化 ChineseCLIP 结构。
        2. checkpoint_path: 可选。如果有，则加载全量字典覆盖所有参数。
        """

        print(f"Initializing structure from {base_model_path}...")
        base_model = ChineseCLIPModel.from_pretrained(
            base_model_path, 
            torch_dtype=dtype, 
            **kwargs
        )
        embed_dim = base_model.vision_model.config.hidden_size
        model = cls(base_model, embed_dim)

        if checkpoint_path:
            print(f"Loading custom checkpoint from {checkpoint_path}...")
            ckpt_file = Path(checkpoint_path)
            if ckpt_file.is_dir():
                ckpt_file = ckpt_file / "pytorch_model.bin"
            
            if not ckpt_file.exists():
                raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

            state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            # new_state_dict = {}
            # for k, v in state_dict.items():
            #     new_key = k.replace("model.", "").replace("module.", "")
            #     new_state_dict[new_key] = v
            
            msg = model.load_state_dict(state_dict, strict=True)
            print(f"Checkpoint state loaded: {msg}")

        return model