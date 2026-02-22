import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import ChineseCLIPModel

class TGIAdapter(nn.Module):
    """论文中的轻量级适配器，用于将冻结特征映射到医学对齐空间"""
    def __init__(self, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.ln(x + self.net(x))

class CrossAttentionAlignment(nn.Module):
    """DBBA 模块中的交叉注意力，用于将局部特征序列压缩为对齐向量"""
    def __init__(self, embed_dim):
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.scale = embed_dim ** -0.5

    def forward(self, query, key_value):
        # query: [B, 1, D] (通常是文本全局特征)
        # key_value: [B, T, D] (图像局部特征)
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1) # [B, 1, T]

        out = attn @ v # [B, 1, D]
        return out.squeeze(1)

class TGI(nn.Module):
    def __init__(self, model, embed_dim, num_layers=4):
        super().__init__()
        self.embed_dim = embed_dim
        # 1. 核心 Encoder（参数冻结）
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        for param in self.vision_model.parameters(): param.requires_grad = False
        for param in self.text_model.parameters(): param.requires_grad = False

        # 2. TGIF 模块：多尺度融合参数 a_n (对应论文 3.2 节)
        self.layer_weights = nn.Parameter(torch.ones(num_layers))

        # 3. 适配器 (Adapters)
        self.text_adapter = TGIAdapter(embed_dim)
        self.vision_adapter = TGIAdapter(embed_dim)
        self.fused_adapter = TGIAdapter(embed_dim)

        # 4. DBBA 交互模块 (跨模态注意力)
        self.t2i_attention = CrossAttentionAlignment(embed_dim)
        self.i2t_attention = CrossAttentionAlignment(embed_dim)

        # 5. 门控 Loss 权重 (Gate)
        self.gate_linear = nn.Linear(embed_dim * 2, 2)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.zeros_(self.gate_linear.bias)
        for param in self.gate_linear.parameters():
          param.requires_grad = False
        self.logit_scale = nn.Parameter(torch.tensor(4.0))

    def get_image_cls(self, pixel_values):
        """用于零样本分类：获取辅助分支的全局视觉向量 (x_out_g)"""
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        # 辅助路径：取最后一层的池化特征并适配
        x_g = self.visual_projection(vision_outputs.pooler_output)
        x_out_g = self.vision_adapter(x_g)
        return F.normalize(x_out_g, dim=-1)

    def get_text_cls(self, input_ids, attention_mask):
        """用于零样本分类：获取适配后的全局文本向量 (y_out_g)"""
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        y_g = self.text_projection(text_outputs.last_hidden_state[:, 0, :])
        y_out_g = self.text_adapter(y_g)
        return F.normalize(y_out_g, dim=-1)

    def forward(self, pixel_values, input_ids, attention_mask):
        # --- 路径 A: 文本特征提取 ---
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        y_raw_l = self.text_projection(text_outputs.last_hidden_state[:, 1:, :])  # [B, L, D]
        y_raw_g = self.text_projection(text_outputs.last_hidden_state[:, 0, :]) # [B, D]
        
        y_raw_l = F.normalize(y_raw_l, dim=-1)
        y_raw_g = F.normalize(y_raw_g, dim=-1)

        y_out_l = self.text_adapter(y_raw_l)
        y_out_g = self.text_adapter(y_raw_g)
      
        # --- 路径 B: TGIF 语义引导 (Primary Branch) ---
        # 提取中间层特征 (需开启 output_hidden_states)
        vision_outputs = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = vision_outputs.hidden_states[-5:-1]
        
        weighted_feats = []
        for feat in hidden_states:
            # Sn 形状 [B, 1, T]
            feat = F.layer_norm(feat, (self.embed_dim,))
            sn = F.softmax(torch.bmm(y_out_g.unsqueeze(1), feat.transpose(1, 2)) / (self.embed_dim**0.5), dim=-1)
            weighted_feats.append(feat * sn.transpose(1, 2)) # 重加权
        
        # 多尺度聚合
        weights = F.softmax(self.layer_weights, dim=0)
        x_l_weighted = sum(w * f for w, f in zip(weights, weighted_feats))
        x_out_l_pb = self.fused_adapter(x_l_weighted) # 主分支局部

        # --- 路径 C: 原始特征保留 (Auxiliary Branch) ---
        x_l_raw = vision_outputs.last_hidden_state
        x_out_l_ab = self.fused_adapter(x_l_raw) # 辅助分支局部
        
        # 全局视觉特征用于 I2T 和 Gate
        x_g = self.visual_projection(vision_outputs.pooler_output)
        x_out_g = self.vision_adapter(x_g)
        x_out_g = F.normalize(x_out_g, dim=-1)

        # --- DBBA 交互对齐 ---
        x_t2i_pb = self.t2i_attention(y_out_g.unsqueeze(1), x_out_l_pb)
        x_t2i_ab = self.t2i_attention(y_out_g.unsqueeze(1), x_out_l_ab)
        y_i2t = self.i2t_attention(x_out_g.unsqueeze(1), y_out_l)

        # --- Gate 计算 ---
        gate_input = torch.cat([x_out_g, y_out_g], dim=-1)
        gate_weights = F.softmax(self.gate_linear(gate_input), dim=-1) # [B, 2]

        return {
            "x_t2i_pb": F.normalize(x_t2i_pb, dim=-1),
            "x_t2i_ab": F.normalize(x_t2i_ab, dim=-1),
            "y_i2t": F.normalize(y_i2t, dim=-1),
            "gate_weights": gate_weights,
            "logit_scale": self.logit_scale.exp()
        }

    def _infonce_loss(self, v, t, logit_scale):
        logits = logit_scale * v @ t.t() # [B, B]
        labels = torch.arange(v.size(0), device=v.device)
        loss_v2t = F.cross_entropy(logits, labels, reduction='none')
        loss_t2v = F.cross_entropy(logits.t(), labels, reduction='none')
        return (loss_v2t + loss_t2v) / 2.0

    def compute_loss(self, outputs):
        v_pb = outputs["x_t2i_pb"]
        v_ab = outputs["x_t2i_ab"]
        t_gen = outputs["y_i2t"]
        gate = outputs["gate_weights"]
        scale = outputs["logit_scale"]

        l_pb = self._infonce_loss(v_pb, t_gen, scale)
        l_ab = self._infonce_loss(v_ab, t_gen, scale)

        # 动态门控融合
        total_loss = (gate[:, 0] * l_pb + gate[:, 1] * l_ab).mean()

        return {
            "loss": total_loss,
            "l_pb": l_pb.mean().detach(),
            "l_ab": l_ab.mean().detach(),
            "gate_pb": gate[:, 0].mean().detach(),
            "gate_ab": gate[:, 1].mean().detach(),
            "scale": scale.detach(),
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