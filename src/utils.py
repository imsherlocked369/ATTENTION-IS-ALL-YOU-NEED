# src/utils.py
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def print_tensor_shape(name: str, x: torch.Tensor):
    print(f"{name}: shape={tuple(x.shape)}")