import hashlib
import json
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix, save_npz

from backend.bundle import FILES, VERSION, digest, unpack
from backend.production import application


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
