"""Show the top 10 products for each question, to help you choose expected_ids.

  python -m scripts.peek
"""
from app.embeddings import get_embedder
from app.store import get_store

QUESTIONS = [
    "shampoo for oily hair",
    "something to stop my hair from frizzing",
    "make my lips less cracked in winter",
    "nail art kit",
    "sunscreen for my face",
    "remove makeup gently",
    "gift set for a woman who loves skincare",
    "help with dark circles under my eyes",
    "brush for applying foundation",
    "perfume with a fresh scent",
    "acne spot treatment",
    "natural deodorant",
    "hair growth serum",
    "false eyelashes",
    "body wash for sensitive skin",
    "anti aging cream for wrinkles",
    "tool to curl hair",
    "beard care for men",
    "foot cream for cracked heels",
]

store, embedder = get_store(), get_embedder()
for q in QUESTIONS:
    print(f"\n=== {q}")
    for p, score in store.search(embedder.embed([q])[0], 10):
        price = f"${p.price:.2f}" if p.price is not None else "no price"
        print(f"  {p.id}  {score:.2f}  {price:>9}  {p.title[:90]}")