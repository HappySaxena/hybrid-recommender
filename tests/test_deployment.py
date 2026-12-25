import hashlib
import json
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix, save_npz

from backend.bundle import FILES, VERSION, digest, unpack
from backend.production import application


def test_private_release_redirect():
    from backend.bundle import ASSETS, SecureRedirect, asset_request
    request = asset_request(ASSETS + "123", "dummy")
    assert request.get_header("Authorization") == "Bearer dummy"
    assert request.get_header("Accept") == "application/octet-stream"
    redirect = SecureRedirect().redirect_request
    target = redirect(request, None, 302, "", {}, "https://storage.example/archive")
    assert not target.has_header("Authorization")
    with pytest.raises(ValueError):
        redirect(request, None, 302, "", {}, "http://storage.example/archive")
    with pytest.raises(ValueError):
        asset_request("https://example.org/archive", "dummy")


def test_private_release_missing_token(tmp_path, monkeypatch):
    from backend.bundle import ASSETS, provision
    monkeypatch.setenv("AURA_BUNDLE_URL", ASSETS + "938836794")
    monkeypatch.setenv("AURA_SHA256", "0" * 64)
    monkeypatch.delenv("AURA_GITHUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="GitHub token missing"):
        provision(tmp_path)


def fixture_archive(path, version=VERSION, bad=False):
    data = b"{}"
    checks = dict.fromkeys(FILES, hashlib.sha256(data).hexdigest())
    if bad:
        checks["ranking.json"] = "0" * 64
    with ZipFile(path, "w") as archive:
        for name in sorted(FILES):
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(dict(version=version, sha256=checks)))


def test_bundle_verification(tmp_path):
    path = tmp_path / "bundle.zip"
    fixture_archive(path)
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(path, "0" * 64, tmp_path)
    unpack(path, digest(path), tmp_path)
    fixture_archive(path, version=VERSION + 1)
    with pytest.raises(ValueError, match="manifest"):
        unpack(path, digest(path), tmp_path)
    fixture_archive(path, bad=True)
    with pytest.raises(ValueError, match="checksum"):
        unpack(path, digest(path), tmp_path)


def test_spa_and_compact_recommendations(tmp_path, monkeypatch):
    monkeypatch.setenv("API_DATABASE", str(tmp_path / "state.db"))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("SPA")
    (tmp_path / "data").mkdir()
    (tmp_path / "catalogue.jsonl").write_text(
        '["a","soap",10]\n["b","soap bar",1]\n["c","oil",3]\n')
    save_npz(tmp_path / "text.npz", csr_matrix([[1,0],[1,0],[0,1]], dtype="float32"))
    save_npz(tmp_path / "cf.npz", csr_matrix([[0,1,0],[1,0,0],[0,0,0]], dtype="float32"))
    (tmp_path / "ranking.json").write_text(json.dumps(dict(
        method="rrf", pool=10, weights=dict(popularity=.125, item_cf=.5, content=.25, bpr=.125))))
    with TestClient(application(tmp_path, static)) as client:
        for route in ["/", "/catalogue", "/product/a", "/saved", "/insights"]:
            assert client.get(route).text == "SPA"
        assert client.get("/api/products/missing").status_code == 404
        assert client.get("/catalogue.jsonl").status_code == 404
        assert client.get("/health").json()["status"] == "ready"
        token = client.post("/api/sessions").json()["session_id"]
        headers = {"Authorization": "Bearer " + token}
        client.post("/api/feedback", headers=headers, json={"product_id":"a","action":"like"})
        rows = client.post("/api/recommendations", headers=headers, json={}).json()["items"]
        assert [r["product_id"] for r in rows] == ["b"]
        assert set(rows[0]["scores"]) == {"content", "item_cf"}
        for _ in range(29):
            assert client.post("/api/sessions").status_code == 201
        assert client.post("/api/sessions").status_code == 429
        assert client.get("/health").status_code == 200


def test_expired_sessions(tmp_path):
    from backend.database import Store, UnknownSession
    store = Store(tmp_path / "sessions.db", bounded=True)
    token = store.create()
    with store.connection(write=True) as db:
        db.execute("INSERT INTO preferences(session,product) SELECT id,'a' FROM sessions")
        db.execute("UPDATE sessions SET created=datetime('now','-25 hours')")
    with pytest.raises(UnknownSession):
        store.preferences(token)
    active = store.create()
    store.cleanup()
    assert store.preferences(active) == ([], set())
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM preferences").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1


def test_private_export(tmp_path, monkeypatch):
    from pathlib import Path
    archive = Path("private/bundle.zip")
    if not archive.exists():
        pytest.skip("Private export unavailable")
    unpack(archive, archive.with_suffix(".sha256").read_text().strip(), tmp_path)
    monkeypatch.setenv("API_DATABASE", str(tmp_path / "sessions.db"))
    static = tmp_path / "static"
    static.mkdir()
    with TestClient(application(tmp_path, static)) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert client.get("/api/products?limit=1").json()["total"] > 10
        token = client.post("/api/sessions").json()["session_id"]
        headers = {"Authorization": "Bearer " + token}

        def feed():
            result = client.post("/api/recommendations", headers=headers, json={})
            return [p["product_id"] for p in result.json()["items"]]

        initial = feed()
        client.post("/api/feedback", headers=headers,
                    json={"product_id": initial[0], "action": "like"}).raise_for_status()
        assert initial[0] not in feed()
        client.post("/api/sessions/reset", headers=headers).raise_for_status()
        assert feed() == initial
