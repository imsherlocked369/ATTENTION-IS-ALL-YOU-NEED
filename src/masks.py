# src/masks.py
import torch

def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """
    Returns a boolean mask of shape (1, 1, seq_len, seq_len)
    True means 'allowed', False means 'masked out'
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)