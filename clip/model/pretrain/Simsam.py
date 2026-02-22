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
    计算标准的 CLIP 双向对比损失 (保留 Batch 内负样本)
    """
    exp_scale = torch.exp(logit_scale)
    logits_per_image = torch.matmul(image_global, text_global.t()) * exp_scale
    logits_per_text = logits_per_image.t()

    batch_size = text_global.size(0)
    labels = torch.arange(batch_size, device=text_global.device)
    
    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    return (loss_i + loss_t) / 2

def token_cosine_similarity_loss(feat_pred, feat_target, mask):
    """
    基于 SimSiam 思想的 Token 级别余弦相似度损失（无负样本）
    
    feat_pred: [B, M, D] - 在线网络经过 Predictor 的预测特征
    feat_target: [B, M, D] - 目标特征 (detach 后的伪标签，如 tgv_label)
    mask: [B, M, 1] - 用于忽略 padding 的 mask
    """
    # 确保特征在特征维度上是 L2 归一化的
    feat_pred = F.normalize(feat_pred, dim=-1)
    feat_target = F.normalize(feat_target, dim=-1)
    
    # 计算点积 (Cosine Similarity)
    cos_sim = (feat_pred * feat_target).sum(dim=-1, keepdim=True)
    
    # 损失定义：最小化 (1 - 余弦相似度)
    loss = 1.0 - cos_sim
    
    # 消除 Padding 的影响
    mask_m = mask.squeeze(-1)  # [B, M]
    loss = loss.squeeze(-1) * mask_m  # [B, M]
    
    # 求每个样本的平均 loss，再求整个 Batch 的平均
    sample_loss = loss.sum(dim=1) / (mask_m.sum(dim=1) + 1e-6)
    
    return sample_loss.mean()

def variance_loss(x, mask, gamma=1.0):
    """
    针对 Token 级别的方差损失
    x: [B, M, D]
    mask: [B, M, 1]
    """
    mask_flat = mask.view(-1) > 0
    x_active = x.view(-1, x.size(-1))[mask_flat]
    std = torch.sqrt(x_active.var(dim=0) + 1e-4)
    return torch.mean(100 * F.relu(gamma - std) / gamma)

class TokenLevelCLIPSimSiam(nn.Module):
    """
    Encoder-first Token-level ChineseCLIP (SimSiam Style)
    
    - 移除了 Target 网络 (EMA) 和负样本队列
    - 引入 Asymmetric Predictor 破坏对称性防止坍缩
    - 使用 Detach 特征生成伪标签，并基于余弦相似度计算 Token 对齐损失
    """

    def __init__(self, model, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = model.visual_projection
        self.text_projection = model.text_projection

        # 基础特征映射层 (Projection Head)  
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
        
        # ================= 核心机制: 不对称预测头 Predictor =================
        hidden_dim = self.embed_dim // 4  # 降维压缩信息构建信息瓶颈
        
        self.token_visual_predictor = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),  # 替换了 BatchNorm1d
            nn.GELU(),
            nn.Linear(hidden_dim, self.embed_dim)
        )
        
        self.token_text_predictor = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),  # 替换了 BatchNorm1d，防止 [PAD] 污染
            nn.GELU(),
            nn.Linear(hidden_dim, self.embed_dim)
        )
        # ===================================================================

        self.reverseNthLayer = -3
        self.global_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.weight_logit_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        
        self.alpha = 0.7
        self.beta = 0.3
        

    def forward(self, pixel_values, input_ids, attention_mask, train=True):
        v_out = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        t_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        
        image_global = F.normalize(self.visual_projection(v_out.pooler_output), dim=-1)
        text_global = F.normalize(self.text_projection(t_out.last_hidden_state[:, 0, :]), dim=-1)

        v_tokens = F.normalize(self.token_visual_proj(v_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
        t_tokens = F.normalize(self.token_text_proj(t_out.hidden_states[self.reverseNthLayer][:, 1:, :]), dim=-1)
        
        # 1. Stop-Gradient: 生成跨模态伪标签
        with torch.no_grad():
            v_tokens_pseudo = v_tokens.detach()
            t_tokens_pseudo = t_tokens.detach()

            logit_scale = self.weight_logit_scale.exp()
            sim_matrix = torch.matmul(t_tokens_pseudo, v_tokens_pseudo.transpose(-1, -2))
            
            t_mask = attention_mask[:, 1:].unsqueeze(-1).to(v_tokens.dtype)
            
            # TGV: 目标是当前视觉特征
            t2i_attn = F.softmax(sim_matrix * logit_scale, dim=-1)
            tgv_label = torch.matmul(t2i_attn, v_tokens_pseudo) * t_mask
            
            # VGT: 目标是当前文本特征
            i2t_sim = sim_matrix.transpose(-1, -2) * logit_scale
            i2t_sim = i2t_sim.masked_fill(t_mask.transpose(-1, -2) == 0, -1e4)
            i2t_attn = F.softmax(i2t_sim, dim=-1)
            vgt_label = torch.matmul(i2t_attn, t_tokens_pseudo)

        # 2. Asymmetric Predictor: 在线特征经过预测头 (打破对称性)
        B_v, M_v, D_v = v_tokens.shape
        v_tokens_pred = self.token_visual_predictor(v_tokens.view(-1, D_v)).view(B_v, M_v, D_v)
        
        B_t, M_t, D_t = t_tokens.shape
        t_tokens_pred = self.token_text_predictor(t_tokens.view(-1, D_t)).view(B_t, M_t, D_t)
        
        # 将 predictor 输出特征重新归一化
        v_tokens_pred = F.normalize(v_tokens_pred, dim=-1)
        t_tokens_pred = F.normalize(t_tokens_pred, dim=-1)

        return {
            "image_global": image_global,
            "text_global": text_global,
            "global_logit_scale": self.global_logit_scale,
            "t_feat": t_tokens_pred,    # 返回预测后的特征用于算 Loss
            "v_feat": v_tokens_pred,    # 返回预测后的特征用于算 Loss
            "tgv_label": tgv_label,     # 无梯度的目标
            "vgt_label": vgt_label,     # 无梯度的目标
            "v_tokens": v_tokens,      
            "t_tokens": t_tokens,
            "t_mask": t_mask,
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
        # 1. 全局 InfoNCE (保持基本的对比能力)
        l_global = global_loss(
            model_outputs["text_global"],
            model_outputs["image_global"],
            model_outputs["global_logit_scale"]
        )
        
        # 2. Token 级别 SimSiam 损失 (正向对齐)
        l_t2v = token_cosine_similarity_loss(
            feat_pred=model_outputs["t_feat"], 
            feat_target=model_outputs["tgv_label"], 
            mask=model_outputs["t_mask"]
        )
        l_v2t = token_cosine_similarity_loss(
            feat_pred=model_outputs["v_feat"], 
            feat_target=model_outputs["vgt_label"],
            mask=torch.ones_like(model_outputs["v_feat"][:, :, :1])
        )
        l_simsiam = (l_t2v + l_v2t) / 2
        
        # 3. 方差正则 (源头撑开空间)
        l_var_v = variance_loss(
            model_outputs["v_tokens"], 
            torch.ones_like(model_outputs["v_tokens"][:, :, :1])
        )
        l_var_t = variance_loss(
            model_outputs["t_tokens"], 
            model_outputs["t_mask"]
        )
        l_var = (l_var_v + l_var_t) / 2

        mu = 0.1
        total_loss = self.alpha * l_global + self.beta * l_simsiam + mu * l_var

        return {
            "loss": total_loss,
            "global_loss": l_global,
            "simsiam_loss": l_simsiam,
            "variance_loss": l_var,
            "global_scale": model_outputs["global_logit_scale"]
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

            # 设置 strict=False 是极其重要的，因为我们的 predictor 是新初始化的，原来权重里没有
            msg = model.load_state_dict(state_dict, strict=False)
            print(f"Checkpoint state loaded: {msg}")

        return model

