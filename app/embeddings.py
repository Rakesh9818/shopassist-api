"""Turns text into vectors with a free Hugging Face model (runs locally, no API key)."""
from functools import lru_cache

import numpy as np

from app.config import settings


class Embedder:
    def __init__(self, model_name: str = settings.embedding_model):
        # Imported here so tests can run without downloading the model.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True means dot product == cosine similarity.
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64), dtype=np.float32)


@lru_cache
def get_embedder() -> Embedder:
    return Embedder()


def product_text(title: str, description: str, category: str, price: float | None) -> str:
    """The text we embed for each product. Include what shoppers search by."""
    parts = [title, category, description]
    if price is not None:
        parts.append(f"price ${price:.2f}")
    return " | ".join(p for p in parts if p)
