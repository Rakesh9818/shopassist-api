"""Second-pass ranking with a cross-encoder (free Hugging Face model, runs locally).

Vector search compares the question and each product separately, so it can confuse
"oily hair" with "coconut oil". A cross-encoder reads the question and the product
together, so it judges intent better. It is slower, so we only use it on the top
candidates that vector search already found.
"""
from functools import lru_cache

from app.config import settings
from app.schemas import Product


class Reranker:
    def __init__(self, model_name: str = settings.rerank_model):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, products: list[Product], top_k: int) -> list[tuple[Product, float]]:
        if not products:
            return []
        pairs = [(query, f"{p.title} | {p.category} | {p.description[:300]}") for p in products]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(products, scores, strict=True), key=lambda x: float(x[1]), reverse=True)
        return [(p, float(s)) for p, s in ranked[:top_k]]


@lru_cache
def get_reranker() -> Reranker:
    return Reranker()