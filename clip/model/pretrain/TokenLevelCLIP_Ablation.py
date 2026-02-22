from transformers import ChineseCLIPModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys
import copy
from itertools import chain

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

def global_loss(text_global, image_global, logit_scale):
    """
    计算标准的 CLIP 双向对比损失
    """
    exp_scale = torch.exp(logit_scale)
    logits_per_image = torch.matmul(image_global, text_global.t()) * exp_scale
    logits_per_text = logits_per_image.t()

    batch_size = text_global.size(0)
    labels = torch.arange(batch_size, device=text_global.device)

    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    return (loss_i + loss_t) / 2

def intra_token_contrastive_loss(feat_q, feat_k, mask, logit_scale):
    """
    使用模型自带 logit_scale 的样本内 Token 对比
    feat_q: [B, M, D] - 待学习特征
    feat_k: [B, M, D] - 目标 Label
    mask:   [B, M, 1]
    logit_scale: 模型输出的 token_logit_scale
    """
    B, M, D = feat_q.shape
    device = feat_q.device

    feat_q = F.normalize(feat_q, dim=-1)
    feat_k = F.normalize(feat_k, dim=-1)

    scale = logit_scale.exp() 
    logits = torch.bmm(feat_q, feat_k.transpose(1, 2)) * scale

    mask_m = mask.squeeze(-1) 
    mask_2d = torch.bmm(mask_m.unsqueeze(2), mask_m.unsqueeze(1))
    logits = logits.masked_fill(mask_2d == 0, -1e4)
    labels = torch.arange(M, device=device).unsqueeze(0).expand(B, -1)

    loss = F.cross_entropy(logits.view(-1, M), labels.reshape(-1), reduction='none')
    
    loss = loss.view(B, M) * mask_m
    sample_loss = loss.sum(dim=1) / (mask_m.sum(dim=1) + 1e-6)
    
    return sample_loss.mean()

class TokenLevelCLIPAblation(nn.Module):
    """
    Encoder-first Token-level ChineseCLIP (Ablation Study Version)
    
    - 移除了 Target 网络 (EMA)
    - 使用 Online 网络实时输出的 Detach 特征来生成 TGV 和 VGT 标签
    """

    def __init__(self, model, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = model.visual_projection
        self.text_projection = model.text_projection

        self.token_visual_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.token_text_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        
        self.reverseNthLayer = -3
        self.global_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.token_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.weight_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.weight_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.alpha = 0.5
        self.beta = 0.5
        

    def forward(self, pixel_values, input_ids, attention_mask, train=True):
        v_out = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        t_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

        image_global = F.normalize(self.visual_projection(v_out.pooler_output), dim=-1)
        text_global = F.normalize(self.text_projection(t_out.last_hidden_state[:, 0, :]), dim=-1)

        v_tokens = F.normalize(self.token_visual_proj(v_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
        t_tokens = F.normalize(self.token_text_proj(t_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)

        with torch.no_grad():
            v_tokens_pseudo = v_tokens.detach()
            t_tokens_pseudo = t_tokens.detach()
            logit_scale = self.weight_logit_scale.exp()
            sim_matrix = torch.matmul(t_tokens_pseudo, v_tokens_pseudo.transpose(-1, -2))
            t_mask = attention_mask[:, 1:].unsqueeze(-1).to(v_tokens.dtype) # [B, Mt, 1]
            
            logits_t = sim_matrix * logit_scale
            P_t = torch.exp(logits_t - logits_t.max(dim=-1, keepdim=True)[0])
            P_t = P_t * t_mask
            for _ in range(1):
                P_t = P_t / (P_t.sum(dim=-2, keepdim=True) + 1e-6)
                P_t = P_t / (P_t.sum(dim=-1, keepdim=True) + 1e-6)
                P_t = P_t * t_mask
            tgv_label = torch.matmul(P_t, v_tokens_pseudo) * t_mask

            logits_v = sim_matrix.transpose(-1, -2) * logit_scale
            P_v = torch.exp(logits_v - logits_v.max(dim=-1, keepdim=True)[0])
            v_t_mask = t_mask.transpose(-1, -2)
            P_v = P_v * v_t_mask
            for _ in range(1):
                P_v = P_v / (P_v.sum(dim=-2, keepdim=True) + 1e-6)
                P_v = P_v / (P_v.sum(dim=-1, keepdim=True) + 1e-6)
                P_v = P_v * v_t_mask
            vgt_label = torch.matmul(P_v, t_tokens_pseudo)
        
        return {
            "image_global": image_global,
            "text_global": text_global,
            "global_logit_scale": self.global_logit_scale,
            "t_feat": t_tokens,
            "v_feat": v_tokens,
            "tgv_label": tgv_label,  # 已经在 no_grad 中，默认无需梯度
            "vgt_label": vgt_label,
            "t_mask": t_mask,
            "token_logit_scale": self.token_logit_scale,
            "weight_logit_scale": self.weight_logit_scale
        }
    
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

    def compute_loss(self, model_outputs):
        l_global = global_loss(
            model_outputs["text_global"],
            model_outputs["image_global"],
            model_outputs["global_logit_scale"]
        )
        
        t_scale = model_outputs["token_logit_scale"]
        
        # T -> TGV
        l_t2v = intra_token_contrastive_loss(
            model_outputs["t_feat"], 
            model_outputs["tgv_label"], 
            model_outputs["t_mask"],
            t_scale
        )
        
        l_v2t = intra_token_contrastive_loss(
            model_outputs["v_feat"], 
            model_outputs["vgt_label"],
            torch.ones_like(model_outputs["v_feat"][:, :, :1]),
            t_scale
        )
        l_tokens = (l_t2v + l_v2t) / 2
        total_loss = self.alpha * l_global + self.beta * l_tokens

        return {
            "loss": total_loss,
            "global_loss": l_global,
            "token_loss": l_tokens,
            "global_scale": model_outputs["global_logit_scale"],
            "token_scale": t_scale,
            "weight_logit_scale": model_outputs["weight_logit_scale"]
        }

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        checkpoint_path: str = None,
        dtype: torch.dtype = torch.float16,
        **kwargs
    ):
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

            msg = model.load_state_dict(state_dict, strict=False)
            print(f"Checkpoint state loaded: {msg}")

        return model




# from transformers import ChineseCLIPModel
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from pathlib import Path
# import sys
# import copy
# from itertools import chain

# project_root = Path(__file__).parent.parent.parent.resolve()
# sys.path.insert(0, str(project_root))

# def global_loss(text_global, image_global, logit_scale):
#     """
#     计算标准的 CLIP 双向对比损失
#     """
#     exp_scale = torch.exp(logit_scale)
#     logits_per_image = torch.matmul(image_global, text_global.t()) * exp_scale
#     logits_per_text = logits_per_image.t()

#     batch_size = text_global.size(0)
#     labels = torch.arange(batch_size, device=text_global.device)

#     loss_i = F.cross_entropy(logits_per_image, labels)
#     loss_t = F.cross_entropy(logits_per_text, labels)
#     return (loss_i + loss_t) / 2

# def intra_token_contrastive_loss(feat_q, feat_k, mask, logit_scale):
#     """
#     使用模型自带 logit_scale 的样本内 Token 对比
#     feat_q: [B, M, D] - 待学习特征
#     feat_k: [B, M, D] - 目标 Label
#     mask:   [B, M, 1]
#     logit_scale: 模型输出的 token_logit_scale
#     """
#     B, M, D = feat_q.shape
#     device = feat_q.device

#     feat_q = F.normalize(feat_q, dim=-1)
#     feat_k = F.normalize(feat_k, dim=-1)

#     scale = logit_scale.exp() 
#     logits = torch.bmm(feat_q, feat_k.transpose(1, 2)) * scale

#     mask_m = mask.squeeze(-1) 
#     mask_2d = torch.bmm(mask_m.unsqueeze(2), mask_m.unsqueeze(1))
#     logits = logits.masked_fill(mask_2d == 0, -1e4)
#     labels = torch.arange(M, device=device).unsqueeze(0).expand(B, -1)

#     loss = F.cross_entropy(logits.view(-1, M), labels.reshape(-1), reduction='none')
    
#     loss = loss.view(B, M) * mask_m
#     sample_loss = loss.sum(dim=1) / (mask_m.sum(dim=1) + 1e-6)
    
#     return sample_loss.mean()

# class TokenLevelCLIPAblation(nn.Module):
#     """
#     Encoder-first Token-level ChineseCLIP (Ablation Study Version)
    
#     - 移除了 Target 网络 (EMA)
#     - 使用 Online 网络实时输出的 Detach 特征来生成 TGV 和 VGT 标签
#     """

#     def __init__(self, model, embed_dim):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.vision_model = model.vision_model
#         self.text_model = model.text_model
#         self.visual_projection = model.visual_projection
#         self.text_projection = model.text_projection

#         self.token_visual_proj = nn.Sequential(
#             nn.Linear(self.embed_dim, self.embed_dim),
#             nn.GELU(),
#             nn.Linear(self.embed_dim, self.embed_dim)
#         )
#         self.token_text_proj = nn.Sequential(
#             nn.Linear(self.embed_dim, self.embed_dim),
#             nn.GELU(),
#             nn.Linear(self.embed_dim, self.embed_dim)
#         )
        
#         self.reverseNthLayer = -3
#         self.global_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
#         self.token_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
#         self.weight_logit_scale_token = nn.Parameter(torch.tensor(0.0), requires_grad=False)
#         self.weight_logit_scale_patch = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        
#         self.alpha = 0.5
#         self.beta = 0.5
        

#     def forward(self, pixel_values, input_ids, attention_mask, train=True):
#         v_out = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
#         t_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        
#         image_global = F.normalize(self.visual_projection(v_out.pooler_output), dim=-1)
#         text_global = F.normalize(self.text_projection(t_out.last_hidden_state[:, 0, :]), dim=-1)

#         v_tokens = F.normalize(self.token_visual_proj(v_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
#         t_tokens = F.normalize(self.token_text_proj(t_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)

#         with torch.no_grad():
#             v_tokens_pseudo = v_tokens.detach()
#             t_tokens_pseudo = t_tokens.detach()
#             sim_matrix = torch.matmul(t_tokens_pseudo, v_tokens_pseudo.transpose(-1, -2))
            
#             logits = sim_matrix * self.weight_logit_scale_token.exp()
#             logits_safe = logits - logits.max(dim=-1, keepdim=True)[0]
#             P = torch.exp(logits_safe)
#             t_mask = attention_mask[:, 1:].unsqueeze(-1).to(v_tokens.dtype)
#             P = P * t_mask
#             for _ in range(2):
#                 P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
#                 P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
#                 P = P * t_mask
#             t2i_attn = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
#             tgv_label = torch.matmul(t2i_attn, v_tokens_pseudo) * t_mask

#             vgt_logits = sim_matrix.transpose(-1, -2) * self.weight_logit_scale_patch.exp()
#             vgt_logits = vgt_logits.masked_fill(t_mask.transpose(-1, -2) == 0, -1e4)
#             vgt_attn = F.softmax(vgt_logits, dim=-1)
#             vgt_label = torch.matmul(vgt_attn, t_tokens_pseudo)

#         return {
#             "image_global": image_global,
#             "text_global": text_global,
#             "global_logit_scale": self.global_logit_scale,
#             "t_feat": t_tokens,
#             "v_feat": v_tokens,
#             "tgv_label": tgv_label,  # 已经在 no_grad 中，默认无需梯度
#             "vgt_label": vgt_label,
#             "t_mask": t_mask,
#             "token_logit_scale": self.token_logit_scale,
#             "weight_logit_scale": self.weight_logit_scale
#         }
    
#     def get_image_cls(self, pixel_values: torch.Tensor) -> torch.Tensor:
#         vision_outputs = self.vision_model(pixel_values=pixel_values)
#         image_cls = vision_outputs.pooler_output
#         image_global = self.visual_projection(image_cls)
#         image_global = F.normalize(image_global, dim=-1)
#         return image_global

#     def get_text_cls(
#         self,
#         input_ids: torch.Tensor,
#         attention_mask: torch.Tensor
#     ) -> torch.Tensor:
#         text_outputs = self.text_model(
#             input_ids=input_ids,
#             attention_mask=attention_mask
#         )
#         text_cls = text_outputs.last_hidden_state[:, 0, :]
#         text_global = self.text_projection(text_cls)
#         text_global = F.normalize(text_global, dim=-1)
#         return text_global

#     def compute_loss(self, model_outputs):
#         l_global = global_loss(
#             model_outputs["text_global"],
#             model_outputs["image_global"],
#             model_outputs["global_logit_scale"]
#         )
        
#         t_scale = model_outputs["token_logit_scale"]
        
#         # T -> TGV
#         l_t2v = intra_token_contrastive_loss(
#             model_outputs["t_feat"], 
#             model_outputs["tgv_label"], 
#             model_outputs["t_mask"],
#             t_scale
#         )
        
#         l_v2t = intra_token_contrastive_loss(
#             model_outputs["v_feat"], 
#             model_outputs["vgt_label"],
#             torch.ones_like(model_outputs["v_feat"][:, :, :1]),
#             t_scale
#         )
#         l_tokens = (l_t2v + l_v2t) / 2
#         total_loss = self.alpha * l_global + self.beta * l_tokens

#         return {
#             "loss": total_loss,
#             "global_loss": l_global,
#             "token_loss": l_tokens,
#             "global_scale": model_outputs["global_logit_scale"],
#             "token_scale": t_scale,
#             "weight_logit_scale": model_outputs["weight_logit_scale"]
#         }

#     @classmethod
#     def from_pretrained(
#         cls,
#         base_model_path: str,
#         checkpoint_path: str = None,
#         dtype: torch.dtype = torch.float16,
#         **kwargs
#     ):
#         print(f"Initializing structure from {base_model_path}...")
#         base_model = ChineseCLIPModel.from_pretrained(
#             base_model_path, 
#             torch_dtype=dtype, 
#             **kwargs
#         )
#         embed_dim = base_model.vision_model.config.hidden_size
#         model = cls(base_model, embed_dim)

#         if checkpoint_path:
#             print(f"Loading custom checkpoint from {checkpoint_path}...")
#             ckpt_file = Path(checkpoint_path)
#             if ckpt_file.is_dir():
#                 ckpt_file = ckpt_file / "pytorch_model.bin"
            
#             if not ckpt_file.exists():
#                 raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

#             state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True)
#             if "state_dict" in state_dict:
#                 state_dict = state_dict["state_dict"]

#             msg = model.load_state_dict(state_dict, strict=False)
#             print(f"Checkpoint state loaded: {msg}")

#         return model