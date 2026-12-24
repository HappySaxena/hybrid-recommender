"""Local stress probe against the disposable benchmark container."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from deploy.benchmark import request


def run():
    token = request("/api/sessions", {})["session_id"]
    try:
        seeds = [r["product_id"] for i in range(10)
                 for r in request(f"/api/products?offset={i*50}&limit=50")["items"]]
        for product in seeds:
            request("/api/feedback", {"action": "like", "product_id": product}, token)
        start = perf_counter()
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda _: request("/api/recommendations", {}, token), range(32)))
        assert all(r == rows[0] for r in rows)
        assert not set(seeds).intersection(p["product_id"] for p in rows[0]["items"])
        print("500 likes, 32 recommendations, 8 clients, elapsed s", perf_counter()-start)
    finally:
        request("/api/sessions/reset", {}, token)


if __name__ == "__main__":
    run()
