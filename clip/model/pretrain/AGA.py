import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ChineseCLIPModel
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

class AGA(nn.Module):
    """
    A simple wrapper around the original ChineseCLIPModel,
    providing the same interface as TokenLevelChineseCLIP (especially the forward method),
    and adapting the model to implement the AGA paper's contrastive losses.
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
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.token_text_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )

        self.t2v_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.0
        )
        self.v2t_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.0
        )
        self.register_buffer("sigma1", torch.tensor(1.0))
        self.register_buffer("sigma2", torch.tensor(1.0))
        self.momentum1 = 0.9995
        self.momentum2 = 0.9999
        self.global_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)  
        self.iga_logit_scale = nn.Parameter(torch.tensor(2.0), requires_grad=True)
        self.bcga_logit_scale = nn.Parameter(torch.tensor(1.0), requires_grad=True)

        for p in self.vision_model.post_layernorm.parameters():
            p.requires_grad = False
            
    def forward(self, pixel_values, input_ids, attention_mask):
        v_out = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        t_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

        image_global = F.normalize(self.visual_projection(v_out.hidden_states[-1][:, 1:, :].mean(dim=1)), dim=-1)
        text_global = F.normalize(self.text_projection(t_out.last_hidden_state[:, 1:, :].mean(dim=1)), dim=-1)

        v_tokens = F.normalize(self.token_visual_proj(v_out.hidden_states[-1][:, 1:, :]), dim=-1)
        t_tokens = F.normalize(self.token_text_proj(t_out.last_hidden_state[:, 1:, :]), dim=-1)

        B, M, D = t_tokens.shape
        _, N, _ = v_tokens.shape

        sim_matrix = torch.bmm(t_tokens, v_tokens.transpose(-1, -2))

        # Min-Max normalize each row (per text token) to [0, 1]
        sim_min = sim_matrix.min(dim=-1, keepdim=True).values
        sim_max = sim_matrix.max(dim=-1, keepdim=True).values
        sim_range = sim_max - sim_min
        sim_range = torch.where(sim_range == 0, torch.ones_like(sim_range), sim_range)
        sim_norm = (sim_matrix - sim_min) / sim_range  # (B, M, N)

        # Update shared threshold σ using momentum
        with torch.no_grad():
            current_mean = sim_norm.mean()  # scalar: μ in Eq.6
            self.sigma1 = self.momentum1 * self.sigma1 + (1 - self.momentum1) * current_mean
            self.sigma2 = self.momentum2 * self.sigma2 + (1 - self.momentum2) * current_mean

        # === Build TGV: group visual tokens per text token ===
        mask_tg = sim_norm >= self.sigma1  # (B, M, N)
        sim_sparse_tg = torch.where(mask_tg, sim_norm, torch.zeros_like(sim_norm))
        row_sum = sim_sparse_tg.sum(dim=-1, keepdim=True)
        row_sum = torch.where(row_sum == 0, torch.ones_like(row_sum), row_sum)
        weights_tg = sim_sparse_tg / row_sum
        TGV = torch.bmm(weights_tg, v_tokens)  # (B, M, D)

        # === Build PGL: group text tokens per visual token ===
        sim_norm_T = sim_norm.transpose(-1, -2)  # (B, N, M)
        mask_vg = sim_norm_T >= self.sigma2      # same σ!
        sim_sparse_vg = torch.where(mask_vg, sim_norm_T, torch.zeros_like(sim_norm_T))
        col_sum = sim_sparse_vg.sum(dim=-1, keepdim=True)
        col_sum = torch.where(col_sum == 0, torch.ones_like(col_sum), col_sum)
        weights_vg = sim_sparse_vg / col_sum
        PGL = torch.bmm(weights_vg, t_tokens)  # (B, N, D)

        enhanced_PGL, _ = self.t2v_attn(
            query=TGV,
            key=PGL,
            value=PGL,
            need_weights=False
        )  # (B, M, D)

        enhanced_TGV, _ = self.v2t_attn(
            query=PGL,
            key=TGV,
            value=TGV,
            need_weights=False
        )  # (B, N, D)

        enhanced_PGL = F.normalize(enhanced_PGL, dim=-1)
        enhanced_TGV = F.normalize(enhanced_TGV, dim=-1)

        outputs = {
            "image_global": image_global,
            "text_global": text_global,
            "t_tokens": t_tokens,
            "v_tokens": v_tokens,
            "TGV": TGV,
            "PGL": PGL,
            "enhanced_TGV": enhanced_TGV,
            "enhanced_PGL": enhanced_PGL,
        }
        return outputs

    def get_image_cls(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        image_global = self.visual_projection(vision_outputs.hidden_states[-1][:, 1:, :].mean(dim=1))
        image_global = F.normalize(image_global, dim=-1)
        return image_global
    
    def get_text_cls(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_global = self.text_projection(text_outputs.last_hidden_state[:, 1:, :].mean(dim=1))
        text_global = F.normalize(text_global, dim=-1)
        return text_global
    
    def compute_loss(self, outputs):
        """
        Compute the five losses as described in the AGA paper:
          - L_g: global contrastive loss (batch-level)
          - L_tf, L_vf: instance-aware grouping alignment (intra-pair)
          - L_gla, L_gva: bidirectional cross-modal grouped alignment (batch-level InfoNCE)
        """
        # Extract from outputs
        image_global = outputs["image_global"]        # (B, D)
        text_global = outputs["text_global"]          # (B, D)
        t_tokens = outputs["t_tokens"]                # (B, M, D)
        v_tokens = outputs["v_tokens"]                # (B, N, D)
        TGV = outputs["TGV"]                          # (B, M, D)
        PGL = outputs["PGL"]                          # (B, N, D)
        enhanced_TGV = outputs["enhanced_TGV"]        # (B, M, D)
        enhanced_PGL = outputs["enhanced_PGL"]        # (B, N, D)

        # Global loss (L_g)
        loss_g = self.compute_global_loss(text_global, image_global)

        # Local IGA losses: intra-pair alignment (L_tf, L_vf)
        loss_tf = self.compute_iga_loss(t_tokens, TGV)   # text-to-visual group
        loss_vf = self.compute_iga_loss(v_tokens, PGL)   # visual-to-text group

        # BCGA losses: use original vs enhanced representations (batch-level InfoNCE)
        loss_gla = self.compute_bcga_loss(TGV, enhanced_PGL)      # L_gla
        loss_gva = self.compute_bcga_loss(PGL, enhanced_TGV)      # L_gva

        total_loss = 0.5 * loss_g + 0.2 * (loss_tf + loss_vf) / 2 + 0.2 * (loss_gla + loss_gva) / 2
        
        return {
            "loss": total_loss,
            "loss_g": loss_g.detach(),
            "loss_tf": loss_tf.detach(),
            "loss_vf": loss_vf.detach(),
            "loss_gla": loss_gla.detach(),
            "loss_gva": loss_gva.detach(),
            "sigma1": self.sigma1.clone(),
            "sigma2": self.sigma2.clone(),
            "global_logit_scale": self.global_logit_scale.detach(),
            "iga_logit_scale": self.iga_logit_scale.detach(),
            "bcga_logit_scale": self.bcga_logit_scale.detach()
        }

    def compute_global_loss(self, text_feat, image_feat):
        """Standard CLIP-style symmetric global contrastive loss."""
        logits_per_image = (image_feat @ text_feat.t()) * self.global_logit_scale.exp()  # (B, B)
        logits_per_text = logits_per_image.t()
        
        batch_size = text_feat.size(0)
        labels = torch.arange(batch_size, device=text_feat.device)

        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text, labels)
        return (loss_i2t + loss_t2i) / 2.0

    def compute_iga_loss(self, anchors, positives):
        """
        Intra-pair InfoNCE loss for IGA (Instance-aware Group Alignment).
        Only negatives within the same sample (no cross-sample).
        - anchors: (B, K, D), e.g., t_tokens or v_tokens
        - positives: (B, K, D), e.g., TGV or PGL (grouped rep of same instance)
        """
        B, K, D = anchors.shape
        device = anchors.device

        # Already normalized in forward, but re-normalize for safety
        anchors = F.normalize(anchors, dim=-1)
        positives = F.normalize(positives, dim=-1)

        # Similarity matrix per sample: (B, K, K)
        sim = torch.bmm(anchors, positives.transpose(-1, -2))  # (B, K, K)
        sim = sim * self.iga_logit_scale.exp()  # temperature scaling

        # Labels: each token aligns with its own group (diagonal)
        labels = torch.arange(K, device=device).expand(B, -1)  # (B, K)

        # Compute CE over K classes for each of B*K queries
        loss = F.cross_entropy(sim.reshape(-1, K), labels.reshape(-1), reduction='mean')
        return loss

    def compute_bcga_loss(self, query_groups, key_groups):
        """
        Batch-level InfoNCE loss for BCGA (Bidirectional Cross-modal Group Alignment).
        Treat every group embedding as an independent instance.
        - query_groups: (B, K, D), e.g., TGV
        - key_groups: (B, K, D), e.g., enhanced_TGV (from cross-attention)
        - Positive pair: same index across flattened batch (i.e., i ↔ i)
        - Negative pairs: all other groups in the entire batch
        """
        B, K, D = query_groups.shape
        device = query_groups.device

        # Flatten to (B*K, D)
        q_flat = query_groups.contiguous().view(-1, D)
        k_flat = key_groups.contiguous().view(-1, D)

        q_flat = F.normalize(q_flat, dim=-1)
        k_flat = F.normalize(k_flat, dim=-1)

        # Cosine similarity scaled by temperature
        logits = torch.matmul(q_flat, k_flat.t()) * self.bcga_logit_scale.exp()  # (BK, BK)

        # Labels: identity mapping (each group matches its enhanced version)
        labels = torch.arange(q_flat.size(0), device=device)

        loss = F.cross_entropy(logits, labels)
        return loss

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