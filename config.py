# config.py
from dataclasses import dataclass

@dataclass
class ExplorerConfig:
    d_model: int = 32
    num_heads: int = 4
    use_scaling: bool = True
    use_positional_encoding: bool = True
    use_causal_mask: bool = False
    seed: int = 42