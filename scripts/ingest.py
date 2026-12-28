"""Load products into the vector store.

Examples:
  # the small sample file in this repo
  python -m scripts.ingest --jsonl data/sample_products.jsonl

  # any Hugging Face dataset: map its column names to ours
  python -m scripts.ingest --hf <owner/dataset> --split train --limit 5000 \
      --id-col parent_asin --title-col title --desc-col description \
      --category-col main_category --price-col price --rating-col average_rating
"""
import argparse
import json
import re

from app.embeddings import get_embedder, product_text
from app.schemas import Product
from app.store import get_store


def to_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def rows_from_hf(args):
    from datasets import load_dataset

    ds = load_dataset(args.hf, args.config, split=args.split, streaming=True)
    for i, row in enumerate(ds):
        if i >= args.limit:
            break
        yield {
            "id": to_text(row.get(args.id_col)) or f"p{i}",
            "title": to_text(row.get(args.title_col)),
            "description": to_text(row.get(args.desc_col))[:1000] if args.desc_col else "",
            "category": to_text(row.get(args.category_col)) if args.category_col else "",
            "price": to_float(row.get(args.price_col)) if args.price_col else None,
            "rating": to_float(row.get(args.rating_col)) if args.rating_col else None,
        }


def rows_from_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl")
    ap.add_argument("--hf")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--title-col", default="title")
    ap.add_argument("--desc-col", default="description")
    ap.add_argument("--category-col", default="category")
    ap.add_argument("--price-col", default="price")
    ap.add_argument("--rating-col", default="rating")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    rows = rows_from_hf(args) if args.hf else rows_from_jsonl(args.jsonl or "data/sample_products.jsonl")
    store, embedder = get_store(), get_embedder()
    batch, skipped, total = [], 0, 0

    def flush():
        nonlocal total
        if not batch:
            return
        vectors = embedder.embed([product_text(p.title, p.description, p.category, p.price) for p in batch])
        store.upsert(batch, vectors)
        total += len(batch)
        print(f"ingested {total}")
        batch.clear()

    for row in rows:
        try:
            p = Product(**row)
        except Exception:  # noqa: BLE001 - skip rows that fail validation (missing title, bad price...)
            skipped += 1
            continue
        batch.append(p)
        if len(batch) >= args.batch:
            flush()
    flush()
    print(f"done: {total} products stored, {skipped} skipped, {store.count()} in the store")


if __name__ == "__main__":
    main()
