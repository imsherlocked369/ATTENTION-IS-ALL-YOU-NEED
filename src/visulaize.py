# src/visualize.py
import matplotlib.pyplot as plt
import torch
from typing import List, Optional

def plot_attention_head(
    attn: torch.Tensor,       # (L, L)
    tokens: List[str],
    title: str = "Attention Head"
):
    attn_np = attn.detach().cpu().numpy()

    plt.figure(figsize=(6, 5))
    plt.imshow(attn_np, aspect='auto')
    plt.colorbar()
    plt.xticks(range(len(tokens)), tokens, rotation=45, ha='right')
    plt.yticks(range(len(tokens)), tokens)
    plt.xlabel("Key tokens")
    plt.ylabel("Query tokens")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_all_heads(
    attn_weights: torch.Tensor,   # (B, H, L, L)
    tokens: List[str],
    batch_idx: int = 0
):
    B, H, L, _ = attn_weights.shape
    cols = min(4, H)
    rows = (H + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for h in range(H):
        r, c = divmod(h, cols)
        ax = axes[r][c]
        mat = attn_weights[batch_idx, h].detach().cpu().numpy()
        im = ax.imshow(mat, aspect='auto')
        ax.set_title(f"Head {h}")
        ax.set_xticks(range(L))
        ax.set_yticks(range(L))
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)

    # hide unused axes
    total_axes = rows * cols
    for idx in range(H, total_axes):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    fig.suptitle("Multi-Head Attention Weights", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_average_attention(attn_weights: torch.Tensor, tokens: List[str], batch_idx: int = 0):
    avg = attn_weights[batch_idx].mean(dim=0)  # (L, L)
    plot_attention_head(avg, tokens, title="Average Attention Across Heads")