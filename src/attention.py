# src/attention.py
import math
from typing import Optional, Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, use_scaling: bool = True):
        super().__init__()
        self.use_scaling = use_scaling

    def forward(
        self,
        q: torch.Tensor,  # (B, H, L, Dk)
        k: torch.Tensor,  # (B, H, L, Dk)
        v: torch.Tensor,  # (B, H, L, Dv)
        mask: Optional[torch.Tensor] = None  # (B or 1, 1 or H, L, L), bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # scores: (B, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1))

        if self.use_scaling:
            d_k = q.size(-1)
            scores = scores / math.sqrt(d_k)

        if mask is not None:
            # mask True => keep, False => block
            scores = scores.masked_fill(~mask, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)  # (B, H, L, L)
        output = torch.matmul(attn_weights, v)    # (B, H, L, Dv)

        return output, attn_weights, scores


class MultiHeadAttentionExplorer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, use_scaling: bool = True):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.attn = ScaledDotProductAttention(use_scaling=use_scaling)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model) -> (B, H, L, d_head)
        B, L, _ = x.shape
        x = x.view(B, L, self.num_heads, self.d_head)
        x = x.transpose(1, 2)
        return x

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, L, d_head) -> (B, L, d_model)
        B, H, L, D = x.shape
        x = x.transpose(1, 2).contiguous().view(B, L, H * D)
        return x

    def forward(
        self,
        x: torch.Tensor,                    # (B, L, d_model)
        mask: Optional[torch.Tensor] = None,
        return_debug: bool = True
    ):
        q = self.w_q(x)  # (B, L, d_model)
        k = self.w_k(x)
        v = self.w_v(x)

        qh = self._split_heads(q)  # (B, H, L, d_head)
        kh = self._split_heads(k)
        vh = self._split_heads(v)

        head_outputs, attn_weights, raw_scores = self.attn(qh, kh, vh, mask=mask)
        combined = self._combine_heads(head_outputs)
        out = self.w_o(combined)

        if not return_debug:
            return out

        debug: Dict[str, Any] = {
            "q": q,
            "k": k,
            "v": v,
            "qh": qh,
            "kh": kh,
            "vh": vh,
            "raw_scores": raw_scores,
            "attn_weights": attn_weights,
            "head_outputs": head_outputs,
            "combined": combined,
            "out": out,
        }
        return out, debug