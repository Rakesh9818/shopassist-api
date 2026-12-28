"""Grounded answering with Claude: the model may only use the products we retrieved."""
from __future__ import annotations

import json
import re

from app.config import settings
from app.schemas import Product

SYSTEM = (
    "You are a shopping assistant. Answer ONLY from the products provided in <products>. "
    "If none of them fit the question, say you couldn't find a good match. Never invent products, "
    "prices or features. Cite every product you mention by its id in square brackets, like [p12]. "
    "Keep answers under 120 words."
)


def format_products(products: list[Product]) -> str:
    lines = []
    for p in products:
        price = f"${p.price:.2f}" if p.price is not None else "price unknown"
        rating = f"{p.rating}/5" if p.rating is not None else "no rating"
        lines.append(f"[{p.id}] {p.title} | {p.category} | {price} | {rating} | {p.description[:300]}")
    return "\n".join(lines)


def cited_ids(answer: str, allowed: set[str]) -> list[str]:
    """Guardrail: keep only citations that point at products we actually retrieved."""
    found = re.findall(r"\[([^\[\]\s]{1,64})\]", answer)
    seen, out = set(), []
    for pid in found:
        if pid in allowed and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def get_client():
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key or None)


def answer_question(question: str, products: list[Product], client=None) -> tuple[str, list[str]]:
    if not products:
        return "I couldn't find any products matching that request.", []
    client = client or get_client()
    msg = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=400,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"<products>\n{format_products(products)}\n</products>\n\n"
                                              f"Question: {question}"}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    return text, cited_ids(text, {p.id for p in products})


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
