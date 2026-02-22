import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ChineseCLIPModel
from pathlib import Path
import math
import sys

project_root = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(project_root))

import math
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoVT(nn.Module):
    """
    LoVT-style module (paper-faithful core):
    - Sentence representation: max-pool over token embeddings per sentence (Sec 3.3)
    - Global representations: attention pooling over (patch reps / sentence reps) (Sec 3.3)
    - Alignment model: single-head QKV attention with shared Q,V,O for both directions (Sec 3.4)
    - Losses: global NT-Xent (Eq 3-5), local-image (Eq 6-9), local-report (Eq 10-12), total (Eq 13)
    """

    def __init__(self, model, embed_dim: int, num_heads_pool: int = 4):
        super().__init__()
        self.embed_dim = embed_dim

        # ===== Backbone (CLIP-like) =====
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.visual_projection = model.visual_projection
        self.text_projection = model.text_projection

        # ===== Local projection heads (Sec 3.3; non-shared) =====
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

        # ===== Attention Pooling for GLOBAL (Sec 3.3) =====
        self.image_attn_pool = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads_pool, batch_first=True
        )
        self.text_attn_pool = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads_pool, batch_first=True
        )

        # ===== Alignment model params (Sec 3.4) =====
        # Paper uses single-head QKV attention and shares Q,V,O between directions.
        self.align_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.align_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.align_o = nn.Linear(embed_dim, embed_dim, bias=False)

        # ===== Hyperparameters (paper defaults) =====
        self.lambda_global = 0.75
        self.tau_global = 0.1
        self.tau_local = 0.3

        self.gamma = 1.0
        self.mu = 0.75
        self.nu = 0.75
        
        self.T = 0.2
        self.beta = 0.5
        
        for p in self.vision_model.post_layernorm.parameters():
            p.requires_grad = False
        dtype = next(model.parameters()).dtype
        self.to(dtype=dtype)

    def get_image_cls(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Return global image embedding z_I_bar (B, D)
        """
        device = next(self.parameters()).device
        dtype = self.visual_projection.weight.dtype

        pixel_values = pixel_values.to(device=device, dtype=dtype)

        vision_outputs = self.vision_model(pixel_values=pixel_values)
        patch_tokens = vision_outputs.last_hidden_state[:, 1:, :]  # remove CLS

        # 保证 dtype 一致
        patch_tokens = patch_tokens.to(dtype)

        # attention pooling
        image_query = patch_tokens.mean(dim=1, keepdim=True)  # (B,1,D)

        y_I_bar, _ = self.image_attn_pool(
            query=image_query,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=False
        )

        y_I_bar = y_I_bar.to(dtype)  #

        z_I_bar = F.normalize(
            self.visual_projection(y_I_bar.squeeze(1)),
            dim=-1
        )

        return z_I_bar

    def get_text_cls(
        self,
        sentence_input_ids_list,
        sentence_attention_mask_list,
        num_sentences,
    ):
        device = next(self.parameters()).device
        dtype = self.text_projection.weight.dtype

        flat_ids = torch.cat(sentence_input_ids_list, dim=0).to(device)
        flat_mask = torch.cat(sentence_attention_mask_list, dim=0).to(device)

        text_outputs = self.text_model(
            input_ids=flat_ids,
            attention_mask=flat_mask,
        )

        token_feats = text_outputs.last_hidden_state[:, 1:, :]
        token_mask = flat_mask[:, 1:]
        token_feats = token_feats.masked_fill(
            token_mask.unsqueeze(-1) == 0,
            -1e4
        )

        sentence_vecs = token_feats.max(dim=1).values

        sentence_vecs_split = torch.split(sentence_vecs, num_sentences)

        B = len(num_sentences)
        max_sent = max(num_sentences)

        padded_sent = torch.zeros(B, max_sent, self.embed_dim, device=device, dtype=dtype)
        sent_mask = torch.zeros(B, max_sent, device=device, dtype=torch.bool)

        for i, sent in enumerate(sentence_vecs_split):
            n = sent.size(0)
            if n > 0:
                padded_sent[i, :n] = sent.to(dtype)
                sent_mask[i, :n] = True

        text_query = (
            (padded_sent * sent_mask.unsqueeze(-1).to(dtype))
            .sum(dim=1)
            / sent_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype)
        ).unsqueeze(1)

        y_R_bar, _ = self.text_attn_pool(
            query=text_query,
            key=padded_sent,
            value=padded_sent,
            key_padding_mask=~sent_mask,
            need_weights=False,
        )

        y_R_bar = y_R_bar.to(dtype)

        z_R_bar = F.normalize(
            self.text_projection(y_R_bar.squeeze(1)),
            dim=-1
        )
        return z_R_bar

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Returns:
            z_I_bar: (B, D) global image
            z_R_bar: (B, D) global report
            z_I:     (B, K, D) local image regions/patches
            z_R:     (B, Mmax, D) local report sentences (padded)
            sent_mask: (B, Mmax) bool/int mask (1 valid, 0 pad)
            w_I: (B, 1, K) attention pooling weights (detached later in loss)
            w_R: (B, 1, Mmax) attention pooling weights (detached later in loss)
        """
        pixel_values = batch["pixel_values"]  # (B,C,H,W)
        sentence_input_ids_list: List[torch.Tensor] = batch["sentence_input_ids"]          # List[(Ni, L)]
        sentence_attention_mask_list: List[torch.Tensor] = batch["sentence_attention_mask"]# List[(Ni, L)]
        num_sentences: List[int] = batch["num_sentences"]                                  # List[int]

        B = pixel_values.size(0)
        device = pixel_values.device

        vision_outputs = self.vision_model(pixel_values=pixel_values)
        patch_tokens = vision_outputs.last_hidden_state[:, 1:, :]  # (B, K, D)
        B2, K, D = patch_tokens.shape
        assert B2 == B and D == self.embed_dim, f"Shape mismatch: patch_tokens {patch_tokens.shape}, embed_dim={self.embed_dim}"

        flat_ids = torch.cat(sentence_input_ids_list, dim=0).to(device)   # (total_sent, L)
        flat_mask = torch.cat(sentence_attention_mask_list, dim=0).to(device)

        text_outputs = self.text_model(input_ids=flat_ids, attention_mask=flat_mask)
        token_feats = text_outputs.last_hidden_state  # (total_sent, L, D)
        token_feats = token_feats[:, 1:, :]           # (total_sent, L-1, D)
        token_mask = flat_mask[:, 1:]                 # (total_sent, L-1)
        token_feats = token_feats.masked_fill(token_mask.unsqueeze(-1) == 0, -1e4)
        sentence_vecs = token_feats.max(dim=1).values  # (total_sent, D)

        sentence_vecs_split = torch.split(sentence_vecs, num_sentences)
        max_sent = max(num_sentences) if len(num_sentences) > 0 else 0
        padded_sent = torch.zeros(B, max_sent, D, device=device)
        sent_mask = torch.zeros(B, max_sent, device=device, dtype=torch.bool)

        for i, sent in enumerate(sentence_vecs_split):
            n = sent.size(0)
            if n > 0:
                padded_sent[i, :n] = sent
                sent_mask[i, :n] = True

        # Image global
        image_query = patch_tokens.mean(dim=1, keepdim=True)  # (B,1,D)
        y_I_bar, w_I = self.image_attn_pool(
            query=image_query,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True
        )

        # Text global
        if max_sent > 0:
            text_query = (
                (padded_sent * sent_mask.unsqueeze(-1).to(dtype=padded_sent.dtype)).sum(dim=1)
                / sent_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=padded_sent.dtype)
            ).unsqueeze(1)  # (B,1,D)

            y_R_bar, w_R = self.text_attn_pool(
                query=text_query,
                key=padded_sent,
                value=padded_sent,
                key_padding_mask=~sent_mask,   # True means "ignore"
                need_weights=True
            )  # y_R_bar: (B,1,D), w_R: (B,1,Mmax)
        else:
            y_R_bar = torch.zeros(B, 1, D, device=device)
            w_R = torch.zeros(B, 1, 0, device=device)

        z_I = F.normalize(self.local_visual_projection(patch_tokens), dim=-1)  # (B,K,D)
        z_R = F.normalize(self.local_text_projection(padded_sent), dim=-1)     # (B,Mmax,D)
        z_I_bar = F.normalize(self.visual_projection(y_I_bar.squeeze(1)), dim=-1)  # (B,D)
        z_R_bar = F.normalize(self.text_projection(y_R_bar.squeeze(1)), dim=-1)    # (B,D)
        z_R_to_I, z_I_to_R = self.cross_align(z_I, z_R, sent_mask)

        return {
            "z_I_bar": z_I_bar,
            "z_R_bar": z_R_bar,
            "z_I": z_I,
            "z_R": z_R,
            "sent_mask": sent_mask,  # bool
            "w_I": w_I,              # (B,1,K)
            "w_R": w_R,              # (B,1,Mmax)
            "z_R_to_I": z_R_to_I,    # (B,K,D)
            "z_I_to_R": z_I_to_R
        }

    def cross_align(
        self,
        z_I: torch.Tensor,       # (B,K,D)
        z_R: torch.Tensor,       # (B,M,D)
        sent_mask: torch.Tensor  # (B,M) bool
    ):
        B, K, D = z_I.shape
        M = z_R.size(1)

        Q_I = self.align_q(z_I)  # (B,K,D)
        Q_R = self.align_q(z_R)  # (B,M,D)
        V_I = self.align_v(z_I)  # (B,K,D)
        V_R = self.align_v(z_R)  # (B,M,D)

        scores_I = torch.matmul(Q_R, Q_I.transpose(1, 2)) / math.sqrt(D)  # (B,M,K)
        scores_I = scores_I.masked_fill(~sent_mask.unsqueeze(-1), -1e4)   # mask invalid sentences
        alpha_I = F.softmax(scores_I, dim=-1)                              # softmax over k
        z_I_to_R = self.align_o(torch.matmul(alpha_I, V_I))                # (B,M,D)  (paper calls z^{I→R}_m)

        # image -> sentence: each region attends all sentences (Eq 2)
        scores_R = torch.matmul(Q_I, Q_R.transpose(1, 2)) / math.sqrt(D)  # (B,K,M)
        scores_R = scores_R.masked_fill(~sent_mask.unsqueeze(1), -1e4)    # mask invalid sentence keys
        alpha_R = F.softmax(scores_R, dim=-1)                              # softmax over m
        z_R_to_I = self.align_o(torch.matmul(alpha_R, V_R))                # (B,K,D)  (paper calls z^{R→I}_k)
        return z_R_to_I, z_I_to_R  # (B,K,D), (B,M,D)

    def compute_global_loss(self, z_I_bar: torch.Tensor, z_R_bar: torch.Tensor) -> torch.Tensor:
        B = z_I_bar.size(0)
        logits = (z_I_bar @ z_R_bar.t()) / self.tau_global
        labels = torch.arange(B, device=z_I_bar.device)
        loss_I2R = F.cross_entropy(logits, labels)
        loss_R2I = F.cross_entropy(logits.t(), labels)
        return self.lambda_global * loss_I2R + (1 - self.lambda_global) * loss_R2I

    def compute_spatial_p(self, K: int, device: torch.device) -> torch.Tensor:
        side = int(math.isqrt(K))
        if side * side != K:
            raise ValueError(f"K={K} is not a perfect square. LoVT paper uses grid regions; ensure ViT patches form square.")
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(side, dtype=torch.float32, device=device),
                torch.arange(side, dtype=torch.float32, device=device),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)  # (K,2)

        dist = torch.cdist(coords, coords)  # (K,K)
        dist = dist / dist.max()

        mask = (dist <= self.T).float()
        w = torch.exp(-dist / self.beta) * mask
        w_sum = w.sum(dim=-1, keepdim=True)
        p = w / w_sum
        return p  # (K,K)

    def compute_local_image_loss(
        self,
        z_I: torch.Tensor,        # (B,K,D)
        z_R_to_I: torch.Tensor,   # (B,K,D)
        w_I: torch.Tensor         # (B,1,K)
    ) -> torch.Tensor:
        B, K, D = z_I.shape
        device = z_I.device

        # logits between regions and cross-modal regions
        logits1 = torch.matmul(z_I, z_R_to_I.transpose(1, 2)) / self.tau_local      # (B,K,K)
        logits2 = torch.matmul(z_R_to_I, z_I.transpose(1, 2)) / self.tau_local      # (B,K,K)
        log_q1 = F.log_softmax(logits1, dim=-1)
        log_q2 = F.log_softmax(logits2, dim=-1)

        p = self.compute_spatial_p(K, device)  # (K,K)

        # weights from attn pooling (paper: do not backprop through weights)
        w = w_I.squeeze(1).detach()  # (B,K)

        loss1_per_k = -(p.unsqueeze(0) * log_q1).sum(dim=-1)  # (B,K)
        loss2_per_k = -(p.unsqueeze(0) * log_q2).sum(dim=-1)  # (B,K)

        loss1 = (w * loss1_per_k).sum(dim=-1).mean()
        loss2 = (w * loss2_per_k).sum(dim=-1).mean()

        return 0.5 * (loss1 + loss2)

    def compute_local_report_loss(
        self,
        z_R: torch.Tensor,        # (B,M,D)
        z_I_to_R: torch.Tensor,   # (B,M,D)
        sent_mask: torch.Tensor,  # (B,M) bool
        w_R: torch.Tensor         # (B,1,M)
    ) -> torch.Tensor:
        B, M, D = z_R.shape

        logits1 = torch.matmul(z_R, z_I_to_R.transpose(1, 2)) / self.tau_local      # (B,M,M)
        logits2 = torch.matmul(z_I_to_R, z_R.transpose(1, 2)) / self.tau_local      # (B,M,M)

        # mask invalid sentence columns (as negatives/keys)
        logits1 = logits1.masked_fill(~sent_mask.unsqueeze(1), -1e4)
        logits2 = logits2.masked_fill(~sent_mask.unsqueeze(1), -1e4)

        log_q1 = F.log_softmax(logits1, dim=-1)  # (B,M,M)
        log_q2 = F.log_softmax(logits2, dim=-1)  # (B,M,M)

        diag1 = torch.diagonal(log_q1, dim1=1, dim2=2)  # (B,M)
        diag2 = torch.diagonal(log_q2, dim1=1, dim2=2)  # (B,M)

        w = w_R.squeeze(1).detach()  # (B,M)
        valid = sent_mask.float()
        denom = valid.sum().clamp_min(1.0)

        loss1 = -(w * diag1 * valid).sum() / denom
        loss2 = -(w * diag2 * valid).sum() / denom

        return 0.5 * (loss1 + loss2)

    # ------------------------------------------------------------
    # Full loss (Eq 13)
    # ------------------------------------------------------------
    def compute_loss(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        z_I_bar = outputs["z_I_bar"]
        z_R_bar = outputs["z_R_bar"]
        z_I = outputs["z_I"]
        z_R = outputs["z_R"]
        sent_mask = outputs["sent_mask"]
        w_I = outputs["w_I"]
        w_R = outputs["w_R"]
        z_R_to_I, z_I_to_R = outputs["z_R_to_I"], outputs["z_I_to_R"]

        # losses
        L_global = self.compute_global_loss(z_I_bar, z_R_bar)
        L_local_image = self.compute_local_image_loss(z_I, z_R_to_I, w_I)
        L_local_report = self.compute_local_report_loss(z_R, z_I_to_R, sent_mask, w_R)

        total = self.gamma * L_global + self.mu * L_local_image + self.nu * L_local_report

        return {
            "loss": total,
            "loss_global": L_global.detach(),
            "loss_local_image": L_local_image.detach(),
            "loss_local_report": L_local_report.detach(),
        }

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        checkpoint_path: str = None,
        dtype: torch.dtype = torch.float16,
        **kwargs
    ):
        print(f"Initializing LoVT structure from {base_model_path}...")

        base_model = ChineseCLIPModel.from_pretrained(
            base_model_path,
            torch_dtype=dtype,
            **kwargs
        )

        embed_dim = base_model.vision_model.config.hidden_size
        model = cls(base_model, embed_dim)

        target_dtype = next(base_model.parameters()).dtype
        model = model.to(dtype=target_dtype)

        if checkpoint_path:
            print(f"Loading custom checkpoint from {checkpoint_path}...")
            ckpt_file = Path(checkpoint_path)

            if ckpt_file.is_dir():
                ckpt_file = ckpt_file / "pytorch_model.bin"

            if not ckpt_file.exists():
                raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

            state_dict = torch.load(ckpt_file, map_location="cpu")

            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]

            msg = model.load_state_dict(state_dict, strict=True)
            print(f"Checkpoint state loaded: {msg}")

            model = model.to(dtype=target_dtype)

        return model