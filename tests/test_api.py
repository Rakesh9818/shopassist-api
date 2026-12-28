import app.agent as agent_mod
import app.llm as llm
from tests.conftest import HEADERS, PRODUCTS, FakeClient, text_block, tool_block


def ingest(client):
    r = client.post("/ingest", json={"products": PRODUCTS}, headers=HEADERS)
    assert r.status_code == 200
    return r


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_requires_api_key(client):
    assert client.post("/search", json={"query": "shoes"}).status_code == 401
    assert client.post("/search", json={"query": "shoes"}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_validation_errors(client):
    assert client.post("/search", json={"query": "x"}, headers=HEADERS).status_code == 422          # too short
    assert client.post("/search", json={"query": "shoes", "top_k": 99}, headers=HEADERS).status_code == 422
    bad = {"products": [{"id": "p9", "title": "Bad", "price": -5}]}
    assert client.post("/ingest", json=bad, headers=HEADERS).status_code == 422


def test_ingest_and_search(client):
    assert ingest(client).json() == {"ingested": 3, "total": 3}
    hits = client.post("/search", json={"query": "waterproof running shoes"}, headers=HEADERS).json()["hits"]
    assert hits[0]["product"]["id"] == "p1"


def test_search_filters(client):
    ingest(client)
    r = client.post("/search", json={"query": "headphones", "max_price": 100}, headers=HEADERS).json()
    assert all(h["product"]["price"] <= 100 for h in r["hits"])
    r = client.post("/search", json={"query": "anything", "category": "kitchen"}, headers=HEADERS).json()
    assert [h["product"]["id"] for h in r["hits"]] == ["p3"]


def test_ask_is_grounded(client, monkeypatch):
    ingest(client)
    fake = FakeClient([("end_turn", [text_block("Try the TrailRunner [p1]. Also [p999] is great.")])])
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    r = client.post("/ask", json={"question": "waterproof running shoes"}, headers=HEADERS).json()
    assert r["sources"] == ["p1"]          # the made-up citation [p999] is dropped by the guardrail
    assert r["grounded"] is True


def test_ask_with_no_matches_skips_llm(client):
    r = client.post("/ask", json={"question": "anything at all"}, headers=HEADERS).json()
    assert r["grounded"] is False and r["sources"] == []


def test_agent_uses_tools(client, monkeypatch):
    ingest(client)
    fake = FakeClient([
        ("tool_use", [tool_block("search_products", {"query": "coffee maker", "max_price": 80})]),
        ("end_turn", [text_block("The BrewMaster [p3] fits your budget.")]),
    ])
    monkeypatch.setattr(agent_mod, "get_client", lambda: fake)
    r = client.post("/agent", json={"question": "coffee maker under $80"}, headers=HEADERS).json()
    assert r["steps"] == ["search_products"]
    assert r["sources"] == ["p3"] and r["fallback_used"] is False


def test_agent_falls_back_on_unknown_tool_loop(client, monkeypatch):
    ingest(client)
    loop = [("tool_use", [tool_block("delete_database", {})])] * 10
    fake = FakeClient(loop + [("end_turn", [text_block("Fallback pick: [p1]")])])
    monkeypatch.setattr(agent_mod, "get_client", lambda: fake)
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    r = client.post("/agent", json={"question": "running shoes"}, headers=HEADERS).json()
    assert r["fallback_used"] is True
    assert r["steps"][-1] == "fallback_rag"
    assert "delete_database" in r["steps"][0]   # attempted, but the tool was refused


def test_rate_limit(client, monkeypatch):
    import app.auth as auth
    monkeypatch.setattr(auth, "settings", type("S", (), {"api_keys": {"dev-key"}, "rate_limit_per_minute": 2})())
    auth._hits.clear()
    codes = [client.post("/search", json={"query": "shoes"}, headers=HEADERS).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    auth._hits.clear()
