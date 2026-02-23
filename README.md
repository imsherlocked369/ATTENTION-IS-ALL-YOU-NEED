# ATTENTION-IS-ALL-YOU-NEED

This is the project i built from revisiting the paper "Attention is all you need" and Jay Alammar's blog  "https://jalammar.github.io/illustrated-transformer/". I did this because Transformers are often used as a black box. This project makes the **attention mechanism visible and understandable**.
Instead of just calling `nn.MultiheadAttention`, this project implements the core logic manually so you can Understand:

- **What each step does**
- **Why each step exists**
- **How tensor dimensions change**
- **How attention weights are computed**


This project helps you inspect:

- Tokenization → embeddings → positional encoding
- Query / Key / Value projections
- Multi-head splitting and combining
- Scaled dot-product attention
- Optional causal masking
- Per-head and average attention heatmaps
- Tensor shape flow at every step


##  Features

- Manual implementation of **Scaled Dot-Product Attention**
- Manual implementation of **Multi-Head Self-Attention**
- Optional **Sinusoidal Positional Encoding**
- Optional **Causal Masking** (decoder-style attention)
- **Per-head heatmaps** + **Average attention heatmap**
- Shape debugging output for every major tensor
- Simple CLI interface (`main.py`)
- Easy to extend into a Streamlit app / notebook



This project is built for understanding the following concepts deeply:

- Word/token embeddings
- Positional encoding (why Transformers need order info)
- Query / Key / Value (Q, K, V) projections
- Attention scores (`QKᵀ`)
- Scaling by `√d_k`
- Softmax as attention distribution
- Weighted sum over Values
- Why **multiple heads** are useful
- How attention changes with masking / scaling / PE

