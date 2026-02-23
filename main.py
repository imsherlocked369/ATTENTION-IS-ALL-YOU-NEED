# main.py
import torch

from config import ExplorerConfig
from src.tokenizer import SimpleTokenizer
from src.embeddings import TokenEmbedding, SinusoidalPositionalEncoding
from src.attention import MultiHeadAttentionExplorer
from src.masks import causal_mask
from src.visulaize import plot_all_heads, plot_average_attention
from src.utils import set_seed, print_tensor_shape


def run_explorer(sentence: str, cfg: ExplorerConfig):
    set_seed(cfg.seed)

    # --- Tokenizer setup (fit on this sentence + maybe extra examples)
    tokenizer = SimpleTokenizer()
    tokenizer.fit([sentence])

    token_ids = tokenizer.encode(sentence)
    tokens = tokenizer.decode(token_ids)

    x_ids = torch.tensor([token_ids], dtype=torch.long)  # (1, L)
    B, L = x_ids.shape

    # --- Embeddings
    emb = TokenEmbedding(vocab_size=tokenizer.vocab_size, d_model=cfg.d_model)
    pos = SinusoidalPositionalEncoding(d_model=cfg.d_model, max_len=128)

    x = emb(x_ids)  # (1, L, d_model)
    if cfg.use_positional_encoding:
        x = pos(x)

    # --- Mask
    mask = None
    if cfg.use_causal_mask:
        mask = causal_mask(L, device=x.device)  # (1, 1, L, L)

    # --- Multi-head attention
    mha = MultiHeadAttentionExplorer(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        use_scaling=cfg.use_scaling
    )

    out, debug = mha(x, mask=mask, return_debug=True)

    # --- Print shapes
    print("\n=== Shapes ===")
    print_tensor_shape("x (embedded input)", x)
    print_tensor_shape("q", debug["q"])
    print_tensor_shape("qh", debug["qh"])
    print_tensor_shape("raw_scores", debug["raw_scores"])
    print_tensor_shape("attn_weights", debug["attn_weights"])
    print_tensor_shape("head_outputs", debug["head_outputs"])
    print_tensor_shape("combined", debug["combined"])
    print_tensor_shape("out", debug["out"])

    # --- Visualizations
    plot_all_heads(debug["attn_weights"], tokens, batch_idx=0)
    plot_average_attention(debug["attn_weights"], tokens, batch_idx=0)

    return out, debug, tokens


if __name__ == "__main__":
    sentence = input("Enter a sentence: ").strip()
    if not sentence:
        sentence = "the cat sat on the mat"

    cfg = ExplorerConfig(
        d_model=32,
        num_heads=4,
        use_scaling=True,
        use_positional_encoding=True,
        use_causal_mask=False,
        seed=42
    )

    run_explorer(sentence, cfg)