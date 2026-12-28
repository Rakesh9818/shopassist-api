"""Measure whether the system is getting better or worse.

Retrieval: hit rate@k and MRR (is an expected product in the top k, and how high?).
Answers (with --answers, needs ANTHROPIC_API_KEY): groundedness = answer cites only retrieved
products, and cites at least one expected product.

  python -m evals.run_evals                # retrieval only, free
  python -m evals.run_evals --rerank       # same, with the cross-encoder reranker
  python -m evals.run_evals --answers      # also scores /ask answers with Claude
"""
import argparse
import json
import time

from app.config import settings
from app.embeddings import get_embedder
from app.llm import answer_question
from app.store import get_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="evals/questions.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--rerank", action="store_true", help="rerank the top candidates with a cross-encoder")
    args = ap.parse_args()

    cases = json.load(open(args.file, encoding="utf-8"))
    store, embedder = get_store(), get_embedder()
    if store.count() == 0:
        raise SystemExit("The store is empty. Run: python -m scripts.ingest --jsonl data/products.jsonl")

    hits = rr = grounded = correct = 0
    rows = []
    for case in cases:
        vector = embedder.embed([case["question"]])[0]
        if args.rerank:
            from app.rerank import get_reranker

            candidates = store.search(vector, settings.rerank_candidates, case.get("max_price"), case.get("category"))
            results = get_reranker().rerank(case["question"], [p for p, _ in candidates], args.k)
        else:
            results = store.search(vector, args.k, case.get("max_price"), case.get("category"))
        ids = [p.id for p, _ in results]
        expected = set(case["expected_ids"])
        rank = next((i + 1 for i, pid in enumerate(ids) if pid in expected), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        row = {"question": case["question"], "top": [f"{p.id}  {p.title[:70]}" for p, _ in results], "rank": rank}
        if args.answers:
            start = time.perf_counter()
            answer, sources = answer_question(case["question"], [p for p, _ in results])
            row.update(sources=sources, latency_ms=round((time.perf_counter() - start) * 1000))
            grounded += bool(sources) and set(sources) <= set(ids)
            correct += bool(set(sources) & expected)
        rows.append(row)

    n = len(cases)
    print(json.dumps(rows, indent=2))
    print(f"\nRetrieval  hit@{args.k}: {hits / n:.0%}   MRR: {rr / n:.2f}   ({n} questions)")
    if args.answers:
        print(f"Answers    grounded: {grounded / n:.0%}   cites an expected product: {correct / n:.0%}")


if __name__ == "__main__":
    main()