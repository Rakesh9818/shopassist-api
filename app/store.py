"""Vector storage. PgVectorStore for real use, MemoryStore for tests and quick demos.

Both expose the same methods, so the rest of the app doesn't care which one runs.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.config import settings
from app.schemas import Product


class MemoryStore:
    def __init__(self) -> None:
        self.products: dict[str, Product] = {}
        self.vectors: dict[str, np.ndarray] = {}

    def upsert(self, products: list[Product], vectors: np.ndarray) -> None:
        for p, v in zip(products, vectors, strict=True):
            self.products[p.id] = p
            self.vectors[p.id] = v

    def count(self) -> int:
        return len(self.products)

    def get(self, ids: list[str]) -> list[Product]:
        return [self.products[i] for i in ids if i in self.products]

    def search(self, vector: np.ndarray, top_k: int, max_price: float | None = None,
               category: str | None = None) -> list[tuple[Product, float]]:
        scored = []
        for pid, p in self.products.items():
            if max_price is not None and (p.price is None or p.price > max_price):
                continue
            if category and category.lower() not in p.category.lower():
                continue
            scored.append((p, float(np.dot(self.vectors[pid], vector))))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class PgVectorStore:
    """Postgres + pgvector. Works with Supabase or the docker-compose database."""

    def __init__(self, url: str, dim: int):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS products (
                id text PRIMARY KEY,
                title text NOT NULL,
                description text DEFAULT '',
                category text DEFAULT '',
                price double precision,
                rating double precision,
                embedding vector({dim}) NOT NULL
            )""")
        # HNSW index = fast approximate nearest-neighbour search on cosine distance.
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS products_embedding_idx ON products "
            "USING hnsw (embedding vector_cosine_ops)")

    def upsert(self, products: list[Product], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO products (id, title, description, category, price, rating, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, description = EXCLUDED.description,
                     category = EXCLUDED.category, price = EXCLUDED.price, rating = EXCLUDED.rating,
                     embedding = EXCLUDED.embedding""",
                [(p.id, p.title, p.description, p.category, p.price, p.rating, v)
                 for p, v in zip(products, vectors, strict=True)])

    def count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM products").fetchone()[0]

    def get(self, ids: list[str]) -> list[Product]:
        rows = self.conn.execute(
            "SELECT id, title, description, category, price, rating FROM products WHERE id = ANY(%s)",
            (ids,)).fetchall()
        return [Product(id=r[0], title=r[1], description=r[2] or "", category=r[3] or "", price=r[4], rating=r[5])
                for r in rows]

    def search(self, vector: np.ndarray, top_k: int, max_price: float | None = None,
               category: str | None = None) -> list[tuple[Product, float]]:
        where, params = [], []
        if max_price is not None:
            where.append("price <= %s")
            params.append(max_price)
        if category:
            where.append("category ILIKE %s")
            params.append(f"%{category}%")
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        rows = self.conn.execute(
            f"""SELECT id, title, description, category, price, rating, 1 - (embedding <=> %s) AS score
                FROM products {clause} ORDER BY embedding <=> %s LIMIT %s""",
            [vector, *params, vector, top_k]).fetchall()
        return [(Product(id=r[0], title=r[1], description=r[2] or "", category=r[3] or "", price=r[4], rating=r[5]),
                 float(r[6])) for r in rows]


@lru_cache
def get_store() -> MemoryStore | PgVectorStore:
    if settings.database_url:
        return PgVectorStore(settings.database_url, settings.embedding_dim)
    return MemoryStore()
