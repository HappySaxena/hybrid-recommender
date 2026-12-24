from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from src.models import BPR, BPRConfig, Content, ItemCF, Popularity
from src.recommender import Hybrid


@pytest.fixture(scope="module")
def trained():
    items = pd.DataFrame(dict(parent_asin=list("abcde"), categories="", description="",
                              title=["soap", "soap bar", "soap gel", "brush", "oil"]))
    train = pd.DataFrame([("private1","a",5), ("private1","b",5), ("private2","a",4),
                          ("private2","c",5), ("private3","d",4), ("private4","e",2)],
                         columns=["user_id","parent_asin","rating"])
    models = [Popularity(), Content(), ItemCF(), BPR(BPRConfig(max_epochs=1, device="cpu"))]
    return Hybrid(*(m.fit(train, items, items) for m in models), pool=10, method="rrf")


@pytest.fixture
def client(tmp_path, trained):
    settings = Settings(tmp_path / "db.sqlite", tmp_path, tmp_path, ("http://localhost:5173",))
    calls = []

    def load(settings):
        calls.append(settings)
        return trained

    with TestClient(create_app(settings, load)) as api:
        yield api
    assert calls == [settings]


def session(client):
    response = client.post("/sessions")
    assert response.status_code == 201
    return {"Authorization": "Bearer " + response.json()["session_id"]}


def recommend(client, headers):
    response = client.post("/recommendations", headers=headers, json={"k": 5})
    assert response.status_code == 200 and "private" not in response.text
    return response.json()["items"]


def test_catalogue(client):
    assert client.get("/health").json() == {"status": "ready"}
    page = client.get("/products?q=SOAP&limit=1&offset=1").json()
    assert page == {"total": 3, "offset": 1, "items": [client.get("/products/b").json()]}
    assert client.get("/products?q=missing").json()["total"] == 0
    assert client.get("/products/unknown").status_code == 404
    assert client.get("/similar/e").json() == {"items": []}
    rows = client.get("/similar/a?k=2").json()["items"]
    assert {r["product_id"] for r in rows} == {"b","c"}
    assert all(r["explanations"] for r in rows)
    assert "/similar/{product_id}" in client.get("/metrics").json()


def test_personalization_and_reset(client):
    one, two = session(client), session(client)
    assert one != two
    popular = client.get("/popular?k=5").json()["items"]
    assert recommend(client, one) == popular
    for event in [dict(action="rating", rating=5, product_id="a"),
                  dict(action="view", product_id="a"), dict(action="dislike", product_id="b")]:
        assert client.post("/feedback", headers=one, json=event).status_code == 200
    rows = recommend(client, one)
    assert [r["product_id"] for r in rows] == ["c"]
    assert set(rows[0]["scores"]) == {"item_cf","content"}
    assert recommend(client, two) == popular
    assert client.post("/sessions/reset", headers=one).status_code == 200
    assert recommend(client, one) == popular


def test_concurrent_feedback(client):
    headers = session(client)
    events = [dict(action="like", product_id="a"), dict(action="dislike", product_id="b"),
              dict(action="rating", rating=2, product_id="c"), dict(action="view", product_id="e")]
    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(lambda e: client.post("/feedback", headers=headers, json=e), events))
    assert all(r.status_code == 200 for r in responses)
    assert [r["product_id"] for r in recommend(client, headers)] == ["d"]


def test_errors(client):
    headers = session(client)
    for path in ["/products?limit=51", "/products?offset=-1", "/popular?k=0",
                 "/similar/a?k=11", "/products/bad!"]:
        assert client.get(path).status_code == 422
    for payload in [{"k":0}, {"k":True}, {"k":11}, {"user_id":"private1"}]:
        assert client.post("/recommendations", headers=headers, json=payload).status_code == 422
    for token in [{}, {"Authorization":"Bearer " + "x"*43}]:
        assert client.post("/recommendations", headers=token, json={}).status_code == 401
    for event in [dict(action="rating"), dict(action="rating", rating=6),
                  dict(action="like", rating=4), dict(action="click")]:
        response = client.post("/feedback", headers=headers, json=dict(product_id="a", **event))
        assert response.status_code == 422
    assert client.post("/feedback", headers=headers,
                       json=dict(product_id="unknown", action="view")).status_code == 404
    assert client.post("/sessions", content=b"x"*8193).status_code == 413
    for origin, code in [("http://localhost:5173",200),("https://invalid.example",400)]:
        assert client.options("/sessions", headers={"Origin":origin,
                              "Access-Control-Request-Method":"POST"}).status_code == code


def test_session_persists_across_restart(tmp_path, trained):
    settings = Settings(tmp_path / "state.sqlite", tmp_path, tmp_path, ())
    with TestClient(create_app(settings, lambda _: trained)) as first:
        headers = session(first)
        assert first.post("/feedback", headers=headers,
                          json={"product_id":"a","action":"like"}).status_code == 200
        expected = recommend(first, headers)
    with TestClient(create_app(settings, lambda _: trained)) as second:
        assert recommend(second, headers) == expected


def test_modified_checkpoint_rejected_before_deserialization(tmp_path):
    from backend.service import load_models

    lock = tmp_path / "freeze.json"
    lock.write_text('{"files":{"artifacts/popularity.joblib":"wrong"}}')
    (tmp_path / "popularity.joblib").write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unrecognized checkpoint"):
        load_models(Settings(tmp_path / "state.sqlite", tmp_path, lock, ()))
