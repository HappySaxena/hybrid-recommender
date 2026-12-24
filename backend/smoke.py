"""Exercise a running local API without printing any bearer credentials."""
from concurrent.futures import ThreadPoolExecutor
import json
import httpx


def run():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30, trust_env=False) as client:
        def get(path):
            return client.get(path).raise_for_status().json()

        def post(path, payload, headers):
            return client.post(path, json=payload, headers=headers).raise_for_status().json()

        print(get("/health"), get("/products?limit=1")["total"])
        popular = get("/popular")["items"]
        pid = popular[0]["product_id"]
        assert get("/products/" + pid)["product_id"] == pid
        token = post("/sessions", {}, {})["session_id"]
        headers = {"Authorization": "Bearer " + token}
        try:
            assert post("/recommendations", {}, headers)["items"] == popular
            post("/feedback", dict(product_id=pid, action="like"), headers)
            similar = get("/similar/" + pid)["items"]

            def personalized(_):
                return post("/recommendations", {"k": 10}, headers)["items"]

            with ThreadPoolExecutor(4) as pool:
                batches = list(pool.map(personalized, range(20)))
            rows = batches[0]
            assert rows and all(batch == rows for batch in batches)
            assert all(r["product_id"] != pid for r in rows)
            assert [r["product_id"] for r in rows] == [r["product_id"] for r in similar]
            assert "content" in {s for r in rows for s in r["scores"]}
            print("Popular signals", popular[0]["scores"])
            print("Personalized signals", rows[0]["scores"])
            print(json.dumps(get("/metrics"), indent=2))
        finally:
            post("/sessions/reset", {}, headers)
        assert post("/recommendations", {}, headers)["items"] == popular


if __name__ == "__main__":
    run()
