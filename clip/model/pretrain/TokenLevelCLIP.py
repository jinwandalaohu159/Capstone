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

class TokenLevelCLIP(nn.Module):
    """
    Encoder-first Token-level ChineseCLIP
        
    - 不包含 CrossAttention
    - 不在 model 内部计算 tgv / vgt
    - 只负责输出：
        * text_tokens      [B, M, D]
        * image_tokens     [B, N, D]
        * text_global      [B, D]
        * image_global     [B, D]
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

        self.reverseNthLayer = -5
        self.global_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.token_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.weight_logit_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)

        self.momentum = 0.995
        self.alpha = 0.5
        self.beta = 0.5
            
        self.target_vision_model = copy.deepcopy(self.vision_model)
        self.target_text_model = copy.deepcopy(self.text_model)
        self.target_token_visual_proj = copy.deepcopy(self.token_visual_proj)
        self.target_token_text_proj = copy.deepcopy(self.token_text_proj)
        self._freeze_target()
        
    def _freeze_target(self):
        for p in chain(self.target_vision_model.parameters(), 
                       self.target_text_model.parameters(),
                       self.target_token_visual_proj.parameters(), 
                       self.target_token_text_proj.parameters()):
            p.requires_grad = False

    @torch.no_grad()
    def update_target(self):
        """
        在每个 step 的 optimizer.step() 后调用：
        target = m * target + (1 - m) * online
        """
        params_online = chain(self.vision_model.parameters(), 
                              self.text_model.parameters(),
                              self.token_visual_proj.parameters(), 
                              self.token_text_proj.parameters())
        
        params_target = chain(self.target_vision_model.parameters(), 
                              self.target_text_model.parameters(),
                              self.target_token_visual_proj.parameters(), 
                              self.target_token_text_proj.parameters())

        for p_o, p_t in zip(params_online, params_target):
            p_t.data.mul_(self.momentum).add_(p_o.data, alpha=1 - self.momentum)

    def forward(self, pixel_values, input_ids, attention_mask, train=True):
        # 1. Online Forward (提取带梯度的特征)
        v_out = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        t_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        
        image_global = F.normalize(self.visual_projection(v_out.pooler_output), dim=-1)
        text_global = F.normalize(self.text_projection(t_out.last_hidden_state[:, 0, :]), dim=-1)

        v_tokens = F.normalize(self.token_visual_proj(v_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
        t_tokens = F.normalize(self.token_text_proj(t_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)

        with torch.no_grad():
            v_out_tar = self.target_vision_model(pixel_values=pixel_values, output_hidden_states=True)
            t_out_tar = self.target_text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            
            v_tokens_tar = F.normalize(self.target_token_visual_proj(v_out_tar.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
            t_tokens_tar = F.normalize(self.target_token_text_proj(t_out_tar.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)

            logit_scale = self.weight_logit_scale.exp()
            # 用 Target 特征算相似度
            sim_matrix_tar = torch.matmul(t_tokens_tar, v_tokens_tar.transpose(-1, -2))
            
            t_mask = attention_mask[:, 1:].unsqueeze(-1).to(v_tokens.dtype)
            
            # TGV: 目标是 Target 的视觉特征
            t2i_attn = F.softmax(sim_matrix_tar * logit_scale, dim=-1)
            tgv_label = torch.matmul(t2i_attn, v_tokens_tar) * t_mask
            
            # VGT: 目标是 Target 的文本特征
            i2t_sim = sim_matrix_tar.transpose(-1, -2) * logit_scale
            i2t_sim = i2t_sim.masked_fill(t_mask.transpose(-1, -2) == 0, -1e4)
            i2t_attn = F.softmax(i2t_sim, dim=-1)
            vgt_label = torch.matmul(i2t_attn, t_tokens_tar)

        return {
            "image_global": image_global,
            "text_global": text_global,
            "global_logit_scale": self.global_logit_scale,
            "t_feat": t_tokens,
            "v_feat": v_tokens,
            "tgv_label": tgv_label.detach(),
            "vgt_label": vgt_label.detach(),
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
            #print(state_dict.keys())
            # new_state_dict = {}
            # for k, v in state_dict.items():
            #     new_state_dict[k] = v

            msg = model.load_state_dict(state_dict, strict=True)
            print(f"Checkpoint state loaded: {msg}")

        return model
