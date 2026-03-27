"""
Disentangled BART: content–style separation for sarcasm style transfer.

Architecture
============
  Input headline
    → BART Encoder  → mean-pooled hidden state
    → content_head (MLP)  → z_content   (captures *what* is said)
    → style_head   (MLP)  → z_style     (captures sarcasm / neutral tone)
    → [z_content ‖ z_style] → bottleneck projection → prefix tokens
    → BART Decoder (cross-attends to prefix) → reconstructed headline

Disentanglement signals
=======================
  1. Reconstruction loss        – z_content + z_style must jointly reconstruct input
  2. Style classification loss  – z_style alone must predict is_sarcastic
  3. Adversarial loss (GRL)     – z_content must NOT predict is_sarcastic
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import BartForConditionalGeneration


# ---------------------------------------------------------------------------
# Gradient Reversal Layer  (Ganin et al., 2016)
# ---------------------------------------------------------------------------
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, alpha)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------
class DisentangledBART(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/bart-base",
        content_dim: int = 256,
        style_dim: int = 128,
        num_prefix: int = 16,
    ):
        super().__init__()
        self.bart = BartForConditionalGeneration.from_pretrained(model_name)
        hidden = self.bart.config.d_model  # 768 for bart-base

        self.content_dim = content_dim
        self.style_dim = style_dim
        self.num_prefix = num_prefix

        self.content_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, content_dim),
        )
        self.style_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, style_dim),
        )

        self.style_classifier = nn.Sequential(
            nn.Linear(style_dim, style_dim // 2),
            nn.GELU(),
            nn.Linear(style_dim // 2, 2),
        )
        self.adv_classifier = nn.Sequential(
            nn.Linear(content_dim, content_dim // 2),
            nn.GELU(),
            nn.Linear(content_dim // 2, 2),
        )

        self.bottleneck_proj = nn.Linear(
            content_dim + style_dim, num_prefix * hidden
        )

    # ----- encoder --------------------------------------------------------
    def encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc_out = self.bart.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask
        )
        h = enc_out.last_hidden_state  # (B, seq_len, hidden)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        z_content = self.content_head(pooled)
        z_style = self.style_head(pooled)
        return z_content, z_style

    # ----- decoder (teacher-forced) ---------------------------------------
    def decode(
        self,
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = z_content.size(0)
        hidden = self.bart.config.d_model

        z = torch.cat([z_content, z_style], dim=-1)
        prefix = self.bottleneck_proj(z).view(B, self.num_prefix, hidden)
        prefix_mask = torch.ones(
            B, self.num_prefix, device=z.device, dtype=torch.long
        )

        dec_out = self.bart.get_decoder()(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=prefix,
            encoder_attention_mask=prefix_mask,
        )
        logits = self.bart.lm_head(dec_out.last_hidden_state)
        logits = logits + self.bart.final_logits_bias
        return logits

    # ----- autoregressive generation (greedy) -----------------------------
    @torch.no_grad()
    def generate(
        self,
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        max_length: int = 64,
    ) -> torch.Tensor:
        B = z_content.size(0)
        device = z_content.device
        dec_start = self.bart.config.decoder_start_token_id
        eos_id = self.bart.config.eos_token_id

        generated = torch.full(
            (B, 1), dec_start, dtype=torch.long, device=device
        )
        for _ in range(max_length - 1):
            logits = self.decode(z_content, z_style, generated)
            next_tok = logits[:, -1, :].argmax(-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)
            if (next_tok == eos_id).all():
                break
        return generated

    # ----- full forward (training) ----------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None = None,
        adv_alpha: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        z_content, z_style = self.encode(input_ids, attention_mask)
        logits = self.decode(
            z_content, z_style, decoder_input_ids, decoder_attention_mask
        )
        style_logits = self.style_classifier(z_style)
        adv_logits = self.adv_classifier(grad_reverse(z_content, adv_alpha))

        return {
            "logits": logits,
            "style_logits": style_logits,
            "adv_logits": adv_logits,
            "z_content": z_content,
            "z_style": z_style,
        }
