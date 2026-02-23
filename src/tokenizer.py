# src/tokenizer.py
from typing import List, Dict, Tuple

class SimpleTokenizer:
    def __init__(self):
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.fitted = False

    def fit(self, texts: List[str]) -> None:
        vocab = set()
        for text in texts:
            for tok in text.lower().split():
                vocab.add(tok)
        vocab = sorted(vocab)

        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.fitted = True

    def encode(self, text: str) -> List[int]:
        if not self.fitted:
            raise ValueError("Tokenizer not fitted. Call fit() first.")
        return [self.token_to_id[tok] for tok in text.lower().split()]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id_to_token[i] for i in ids]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)