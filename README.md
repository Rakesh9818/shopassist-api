# ShopAssist API

Product Q&A for e-commerce: semantic search over **5,000 real Amazon products** with **pgvector**, a
**cross-encoder reranker**, grounded answers with **RAG**, and a **tool-using agent** with guardrails and a
fallback, all behind a **FastAPI** service with API keys, rate limiting, evaluations, tests, Docker and CI.

> Ask "tool to curl hair" and get a curling iron first, not a hair styling liquid. Ask a question and get an
> answer that cites the exact products it used, never invented ones.

## Results

Measured on 19 hand-labeled shopping questions over 5,000 products from the Amazon Reviews 2023 "All Beauty"
category. Latency is per `/search` request on a laptop CPU, after the models are loaded.

| Version | hit@5 | MRR | Latency |
|---|---|---|---|
| Vector search (all-MiniLM-L6-v2 + pgvector) | 95% | 0.78 | ~40 ms |
| **+ Cross-encoder reranker** (ms-marco-MiniLM-L-6-v2, top 30) | **100%** | **0.81** | ~1.75 s |

**What changed in practice**

| Query | Vector search only | With reranker |
|---|---|---|
| "tool to curl hair" | No curling iron in the top 5; #5 was a styling liquid | Curling irons at #1 and #4 |
| "shampoo for oily hair" | Top 5 were coconut, argan and almond **oil** products | A dry shampoo that "absorbs excess oil" moves into the top 3 |

**Decision:** the reranker gives a modest quality gain for a large latency cost on CPU, so it ships behind a
config flag (`RERANK=true`). In production I would rerank fewer candidates or run it on a GPU, and load the
models at startup so no user waits for the first request.

### How the evaluation was built (and a bias I caught)

- `hit@5`: share of questions with a correct product in the top 5. `MRR`: average of 1 / rank of the first
  correct product (1.0 = always first).
- The first comparison said the reranker was **worse** (MRR 0.78 → 0.62). Reading its results showed why: the
  answer key had been labeled only from the baseline's own top 10, so correct products the reranker found
  (for example a Clinique skincare gift set, actual curling irons) were counted as wrong.
- I re-labeled using **pooled** results from both systems and scored both against the same answer key. That
  is the result in the table above.
- Limits: 19 questions is a small set, so the MRR difference is indicative, not conclusive.

### Data quality finding

One record is titled "Kohinoor Silver Range Basmati Rice" but its description is for an oil-free shampoo. The
reranker ranked it highly for "shampoo for oily hair" because it read the (mismatched) description. A cleaning
rule that flags title/description mismatches would remove records like this before indexing.

## Architecture

```
            ┌─────────────── FastAPI ───────────────┐
 client ──► │ /search   /ask (RAG)   /agent (tools) │ ── API key + rate limit
            └──────┬─────────────┬──────────────────┘
                   │             │
   1. vector search (top 30)   Claude (Anthropic API)
      all-MiniLM-L6-v2         answers only from retrieved products
      Postgres + pgvector      and cites product ids
      (HNSW, cosine)
   2. optional rerank
      cross-encoder → top k
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status and number of products |
| POST | `/ingest` | Embed products and store them in pgvector |
| POST | `/search` | Semantic search with optional `max_price` and `category` filters (+ reranker if enabled) |
| POST | `/ask` | RAG answer that cites product ids; made-up citations are removed |
| POST | `/agent` | Agent that chooses tools (search, compare); falls back to RAG on failure |

All POST endpoints need the header `X-API-Key`. Interactive docs: `http://localhost:8000/docs`.

## Run it

Needs Python 3.10+ and Docker Desktop.

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                 # macOS/Linux: cp .env.example .env
                                       # add ANTHROPIC_API_KEY for /ask and /agent
docker compose up -d db                # Postgres + pgvector
```

### Load the data (Amazon Reviews 2023)

Data comes from the public **Amazon Reviews 2023** dataset by McAuley Lab (UCSD):
https://amazon-reviews-2023.github.io. It is not committed to this repo.

1. Download the **meta** file for **All_Beauty** and put it in `data/`.
2. Clean it and load 5,000 products that have a price:

```bash
python -m scripts.prepare_amazon data/meta_All_Beauty.jsonl --limit 5000 --require-price
python -m scripts.ingest --jsonl data/products.jsonl
uvicorn app.main:app --reload
```

Any other Hugging Face dataset with plain data files also works by mapping its columns:

```bash
python -m scripts.ingest --hf <owner/dataset> --split train --limit 5000 \
  --id-col <id> --title-col <title> --desc-col <description> --category-col <category> \
  --price-col <price> --rating-col <rating>
```

## Evaluations

```bash
python -m evals.run_evals             # vector search: hit@5 and MRR
python -m evals.run_evals --rerank    # same questions, with the cross-encoder reranker
python -m evals.run_evals --answers   # also scores /ask answers for grounding (needs ANTHROPIC_API_KEY)
python -m scripts.peek                # top 10 results per question, to help label new questions
```

## Guardrails

- Pydantic validation on every request (lengths, price >= 0, top_k limits)
- Answers may only cite products that retrieval returned; invented ids are dropped
- The agent can only call known tools, with validated inputs and a step limit
- Any agent failure falls back to plain RAG instead of returning an error
- API keys and per-key rate limiting

## Tests

```bash
pytest -q        # runs offline with a fake embedder and a fake Claude client
```

## Stack

FastAPI · Pydantic · Postgres + pgvector · Hugging Face sentence-transformers (bi-encoder + cross-encoder) ·
Anthropic API (Claude) · pytest · Ruff · Docker · GitHub Actions