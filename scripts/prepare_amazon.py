"""Turn an Amazon Reviews 2023 product file into ShopAssist's product format.

1. Download one category's "meta" file from https://amazon-reviews-2023.github.io
   (for example meta_All_Beauty.jsonl.gz) and put it in the data/ folder.
2. Run:
     python -m scripts.prepare_amazon data/meta_All_Beauty.jsonl.gz --limit 5000
3. Load the result:
     python -m scripts.ingest --jsonl data/products.jsonl

Products with no title are skipped. Price and rating are kept only when present.
"""
import argparse
import gzip
import json


def open_any(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def join(value) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value)


def to_float(value):
    try:
        return float(value) if value not in (None, "", "None") else None
    except (TypeError, ValueError):
        return None


def convert(row: dict) -> dict | None:
    title = join(row.get("title")).strip()
    item_id = join(row.get("parent_asin")).strip()
    if not title or not item_id:
        return None
    # features are short bullet points, description is longer text; keep both, capped
    text = " ".join(part for part in (join(row.get("features")), join(row.get("description"))) if part)
    categories = row.get("categories") or []
    category = categories[-1] if categories else join(row.get("main_category"))
    rating = to_float(row.get("average_rating"))
    price = to_float(row.get("price"))
    return {
        "id": item_id[:64],
        "title": title[:500],
        "description": text[:1000],
        "category": category,
        "price": price if price is not None and price >= 0 else None,
        "rating": rating if rating is not None and 0 <= rating <= 5 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="meta_<Category>.jsonl or .jsonl.gz from Amazon Reviews 2023")
    ap.add_argument("--out", default="data/products.jsonl")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--require-price", action="store_true", help="keep only products that have a price")
    args = ap.parse_args()

    kept = skipped = 0
    with open_any(args.source) as src, open(args.out, "w", encoding="utf-8") as out:
        for line in src:
            if kept >= args.limit:
                break
            if not line.strip():
                continue
            product = convert(json.loads(line))
            if product is None or (args.require_price and product["price"] is None):
                skipped += 1
                continue
            out.write(json.dumps(product, ensure_ascii=False) + "\n")
            kept += 1
    print(f"wrote {kept} products to {args.out} ({skipped} skipped)")


if __name__ == "__main__":
    main()
