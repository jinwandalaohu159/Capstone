import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys
from transformers import ChineseCLIPModel

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

class GLoRIA(nn.Module):
    def __init__(self, model, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = model.visual_projection
        self.text_projection = model.text_projection

        for p in self.vision_model.post_layernorm.parameters():
            p.requires_grad = False

        self.local_visual_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.local_text_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.global_logit_scale = nn.Parameter(torch.tensor(4.0))
        self.tau2 = 0.07
        self.tau3 = 0.07

        dtype = next(model.parameters()).dtype
        self.to(dtype=dtype)

    def forward(self, pixel_values, input_ids, attention_mask, return_loss=True):
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        image_tokens = vision_outputs.last_hidden_state[:, 1:, :]
        image_global = image_tokens.mean(dim=1)
        image_global = self.visual_projection(image_global)
        image_global = F.normalize(image_global, dim=-1)
        image_local = self.local_visual_projection(image_tokens)
        image_local = F.normalize(image_local, dim=-1)

        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_tokens = text_outputs.last_hidden_state[:, 1:, :]
        mask = attention_mask[:, 1:].unsqueeze(-1)
        masked_tokens = text_tokens * mask
        text_global = masked_tokens.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
        text_global = self.text_projection(text_global)
        text_global = F.normalize(text_global, dim=-1)
        text_local = self.local_text_projection(text_tokens)
        text_local = F.normalize(text_local, dim=-1)

        return {
            "logit_scale": self.global_logit_scale,
            "image_global": image_global,
            "text_global": text_global,
            "image_local": image_local,
            "text_local": text_local,
            "attention_mask": attention_mask
        }

    def get_image_cls(self, pixel_values):
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        image_tokens = vision_outputs.last_hidden_state[:, 1:, :]
        image_global = image_tokens.mean(dim=1).to(self.visual_projection.weight.dtype)
        image_global = self.visual_projection(image_global)
        image_global = F.normalize(image_global, dim=-1)
        return image_global

    def get_text_cls(self, input_ids, attention_mask):
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_tokens = text_outputs.last_hidden_state[:, 1:, :]
        mask = attention_mask[:, 1:].unsqueeze(-1)
        masked_tokens = text_tokens * mask
        text_global = masked_tokens.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
        text_global = text_global.to(self.text_projection.weight.dtype)
        text_global = self.text_projection(text_global)
        text_global = F.normalize(text_global, dim=-1)
        return text_global

    def compute_loss(self, outputs):

        image_g = outputs["image_global"]
        text_g = outputs["text_global"]
        image_l = outputs["image_local"]
        text_l = outputs["text_local"]
        logit_scale = outputs["logit_scale"]
        attn_mask = outputs["attention_mask"]

        B = image_g.size(0)
        device = image_g.device
        labels = torch.arange(B, device=device)

        logits_g = logit_scale * image_g @ text_g.t()
        loss_g = (
            F.cross_entropy(logits_g, labels) +
            F.cross_entropy(logits_g.t(), labels)
        ) * 0.5

        image_l = F.normalize(image_l, dim=-1)
        text_l = F.normalize(text_l, dim=-1)

        image_exp = image_l.unsqueeze(1).expand(-1, B, -1, -1)
        text_exp = text_l.unsqueeze(0).expand(B, -1, -1, -1)

        sim = torch.matmul(text_exp, image_exp.transpose(-1, -2))
        attn = F.softmax(sim / self.tau2, dim=-1)
        c = torch.matmul(attn, image_exp)
        word_sim = (c * text_exp).sum(dim=-1)

        word_mask = attn_mask[:, 1:]
        word_mask = word_mask.unsqueeze(0).expand(B, -1, -1)
        word_sim = word_sim.masked_fill(word_mask == 0, -1e4)

        Z = torch.logsumexp(word_sim / self.tau3, dim=-1)

        loss_l = (
            F.cross_entropy(Z / self.tau2, labels) +
            F.cross_entropy((Z / self.tau2).t(), labels)
        ) * 0.5

        total_loss = loss_g + loss_l

        return {
            "loss": total_loss,
            "global_loss": loss_g.detach(),
            "local_loss": loss_l.detach()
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

            
            msg = model.load_state_dict(state_dict, strict=True)
            print(f"Checkpoint state loaded: {msg}")

        return model