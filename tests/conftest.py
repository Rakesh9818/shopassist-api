"""Test setup: a fake embedder and fake Claude client, so tests run offline and free."""
import hashlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.store import MemoryStore

DIM = 64


class FakeEmbedder:
    """Bag-of-words hashed into a vector: similar words -> similar vectors. Good enough for tests."""
    dim = DIM

    def embed(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(name, args, id_="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


class FakeClient:
    """Plays back scripted Claude responses, one per messages.create call."""

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        stop, content = self.scripted.pop(0)
        return SimpleNamespace(stop_reason=stop, content=content)


@pytest.fixture
def store():
    return MemoryStore()


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(main, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(main, "get_store", lambda: store)
    return TestClient(main.app)


HEADERS = {"X-API-Key": "dev-key"}

PRODUCTS = [
    {"id": "p1", "title": "TrailRunner Waterproof Running Shoes", "description": "waterproof trail running shoe",
     "category": "Shoes", "price": 89.99, "rating": 4.5},
    {"id": "p2", "title": "StudioMax Noise Cancelling Headphones", "description": "over-ear headphones",
     "category": "Electronics", "price": 199.99, "rating": 4.6},
    {"id": "p3", "title": "BrewMaster Coffee Maker", "description": "programmable drip coffee maker",
     "category": "Kitchen", "price": 59.99, "rating": 4.3},
]
