"""Request and response models. Pydantic validates every request for us."""
from pydantic import BaseModel, Field


class Product(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=500)
    description: str = ""
    category: str = ""
    price: float | None = Field(default=None, ge=0)
    rating: float | None = Field(default=None, ge=0, le=5)


class IngestRequest(BaseModel):
    products: list[Product] = Field(..., min_length=1, max_length=1000)


class IngestResponse(BaseModel):
    ingested: int
    total: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    max_price: float | None = Field(default=None, ge=0)
    category: str | None = None


class SearchHit(BaseModel):
    product: Product
    score: float


class SearchResponse(BaseModel):
    hits: list[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    max_price: float | None = Field(default=None, ge=0)
    category: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[str]          # product ids the answer is grounded in
    grounded: bool              # False when we refused or fell back


class AgentResponse(AskResponse):
    steps: list[str]            # which tools the agent used, in order
    fallback_used: bool
