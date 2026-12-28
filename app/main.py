"""ShopAssist API: semantic product search, grounded answers (RAG) and a tool-using agent."""
import logging
import time

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.agent import run_agent
from app.auth import require_api_key
from app.config import settings
from app.embeddings import get_embedder, product_text
from app.llm import answer_question
from app.schemas import (
    AgentResponse,
    AskRequest,
    AskResponse,
    IngestRequest,
    IngestResponse,
    Product,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.store import get_store

log = logging.getLogger("shopassist")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="ShopAssist API", version="1.0.0",
              description="Product Q&A with pgvector search, RAG and a tool-using agent.")


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _ranked(query: str, top_k: int, max_price: float | None, category: str | None) -> list[tuple[Product, float]]:
    """Vector search, then (if RERANK=true) re-sort the top candidates with the cross-encoder."""
    vector = get_embedder().embed([query])[0]
    if not settings.rerank:
        return get_store().search(vector, top_k, max_price, category)
    from app.rerank import get_reranker

    candidates = get_store().search(vector, settings.rerank_candidates, max_price, category)
    return get_reranker().rerank(query, [p for p, _ in candidates], top_k)


def _search(query: str, top_k: int, max_price: float | None, category: str | None) -> list[Product]:
    return [p for p, _ in _ranked(query, top_k, max_price, category)]


@app.get("/health")
def health():
    return {"status": "ok", "products": get_store().count()}


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
def ingest(req: IngestRequest):
    texts = [product_text(p.title, p.description, p.category, p.price) for p in req.products]
    vectors = get_embedder().embed(texts)
    store = get_store()
    store.upsert(req.products, vectors)
    return IngestResponse(ingested=len(req.products), total=store.count())


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(require_api_key)])
def search(req: SearchRequest):
    hits = _ranked(req.query, req.top_k, req.max_price, req.category)
    return SearchResponse(hits=[SearchHit(product=p, score=round(s, 4)) for p, s in hits])


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
def ask(req: AskRequest):
    products = _search(req.question, req.top_k, req.max_price, req.category)
    answer, sources = answer_question(req.question, products)
    return AskResponse(answer=answer, sources=sources, grounded=bool(sources))


@app.post("/agent", response_model=AgentResponse, dependencies=[Depends(require_api_key)])
def agent(req: AskRequest):
    result = run_agent(req.question, _search, get_store().get)
    return AgentResponse(**result)
