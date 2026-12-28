"""A tool-using agent with guardrails and a fallback.

Claude decides which tools to call (search, compare). We enforce the rules:
- only known tools, with validated inputs
- a hard limit on steps
- the final answer may only cite products the tools actually returned
- if anything goes wrong, fall back to plain RAG instead of failing
"""
from __future__ import annotations

from typing import Callable

from app.config import settings
from app.llm import SYSTEM, answer_question, cited_ids, format_products, get_client
from app.schemas import Product

TOOLS = [
    {
        "name": "search_products",
        "description": "Semantic search over the product catalog. Use for any product question.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What the shopper wants, in plain words"},
                "max_price": {"type": "number", "description": "Optional maximum price in USD"},
                "category": {"type": "string", "description": "Optional category filter"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "compare_products",
        "description": "Get full details for 2-5 product ids to compare them side by side.",
        "input_schema": {
            "type": "object",
            "properties": {"ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 5}},
            "required": ["ids"],
        },
    },
]

SearchFn = Callable[[str, int, float | None, str | None], list[Product]]
GetFn = Callable[[list[str]], list[Product]]


def run_agent(question: str, search: SearchFn, get: GetFn, client=None,
              max_steps: int = settings.agent_max_steps) -> dict:
    steps: list[str] = []
    seen: dict[str, Product] = {}
    try:
        client = client or get_client()
        messages = [{"role": "user", "content": question}]
        for _ in range(max_steps):
            msg = client.messages.create(model=settings.anthropic_model, max_tokens=600,
                                         system=SYSTEM + " Use the tools to find products before answering.",
                                         tools=TOOLS, messages=messages)
            if msg.stop_reason != "tool_use":
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                sources = cited_ids(text, set(seen))
                if text and (sources or not seen):
                    return {"answer": text, "sources": sources, "grounded": bool(sources), "steps": steps,
                            "fallback_used": False}
                break  # answered without citing what it found -> fall back
            messages.append({"role": "assistant", "content": msg.content})
            results = []
            for block in msg.content:
                if getattr(block, "type", "") != "tool_use":
                    continue
                output = _call_tool(block.name, block.input or {}, search, get, seen)
                steps.append(block.name)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            messages.append({"role": "user", "content": results})
    except Exception as exc:  # noqa: BLE001 - any failure triggers the fallback
        steps.append(f"error:{type(exc).__name__}")

    # Fallback: plain RAG over a direct search.
    products = search(question, 5, None, None)
    answer, sources = answer_question(question, products, client=client)
    return {"answer": answer, "sources": sources, "grounded": bool(sources), "steps": steps + ["fallback_rag"],
            "fallback_used": True}


def _call_tool(name: str, args: dict, search: SearchFn, get: GetFn, seen: dict[str, Product]) -> str:
    if name == "search_products":
        query = str(args.get("query", ""))[:500]
        if len(query) < 2:
            return "Error: query is too short."
        top_k = max(1, min(int(args.get("top_k", 5) or 5), 10))
        max_price = args.get("max_price")
        max_price = float(max_price) if isinstance(max_price, (int, float)) and max_price >= 0 else None
        category = args.get("category") or None
        products = search(query, top_k, max_price, category)
    elif name == "compare_products":
        ids = [str(i) for i in (args.get("ids") or [])][:5]
        products = get(ids)
    else:
        return f"Error: unknown tool {name!r}."
    for p in products:
        seen[p.id] = p
    return format_products(products) if products else "No products found."
