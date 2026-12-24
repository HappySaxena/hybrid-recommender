"""Linux Docker benchmark. Run from repository root with a local image."""
import json
import os
from pathlib import Path
import statistics
import subprocess
from time import perf_counter, sleep
from urllib.request import Request, urlopen
from urllib.error import HTTPError

NAME = "aura-phase7"
PORT = "10000"
BASE = "http://127.0.0.1:" + PORT


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def request(path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(BASE + path, data=data, headers=headers), timeout=10) as response:
        return json.load(response)


def run():
    network = ["--network=host"] if os.getenv("AURA_WSL_HOST") else ["-p", "127.0.0.1:10000:10000"]
    start = perf_counter()
    docker("run", "-d", "--name", NAME, *network, "--memory=512000000", "--memory-swap=512000000",
           "-e", "PORT=" + PORT, "-e", "AURA_SHA256=" + Path("private/bundle.sha256").read_text().strip(),
           "-v", str(Path("private/bundle.zip").resolve()) + ":/run/aura/bundle.zip:ro",
           "auradiscover:local")
    pid = docker("inspect", "-f", "{{.State.Pid}}", NAME)
    group = Path("/sys/fs/cgroup") / Path(f"/proc/{pid}/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    def peak():
        return int((group / "memory.peak").read_text())

    while True:
        try:
            if request("/health")["status"] == "ready":
                break
        except OSError:
            if perf_counter() - start > 60:
                raise
            sleep(.05)
    stats = dict(startup_seconds=perf_counter()-start, startup_peak=peak(),
                 limit=int((group / "memory.max").read_text()))
    assert request("/api/health")["status"] == "ready"
    top = request("/api/popular")["items"]
    seed = top[0]["product_id"]
    assert request("/api/products?limit=1")["total"] == 90369
    assert request("/api/products/" + seed)["product_id"] == seed
    similar = request("/api/similar/" + seed)["items"]
    token = request("/api/sessions", {})["session_id"]
    try:
        request("/api/recommendations", {}, "x"*43)
        raise AssertionError("Invalid session accepted")
    except HTTPError as exc:
        assert exc.code == 401
    for mode in ("empty", "seeded"):
        if mode == "seeded":
            request("/api/feedback", dict(product_id=seed, action="like"), token)
        times = []
        for i in range(110):
            before = perf_counter()
            rows = request("/api/recommendations", {}, token)["items"]
            if i >= 10:
                times.append((perf_counter()-before)*1000)
            if mode == "empty":
                assert rows == top
            else:
                assert rows and [p["product_id"] for p in rows] == [p["product_id"] for p in similar]
                assert all(p["product_id"] != seed for p in rows)
        stats[mode] = dict(http_p50_ms=statistics.median(times), http_p95_ms=sorted(times)[94],
                           peak=peak())
    metrics = request("/api/metrics")
    stats["api"] = metrics.get("/api/recommendations") or metrics["/recommendations"]
    request("/api/sessions/reset", {}, token)
    assert request("/api/recommendations", {}, token)["items"] == top
    stats["peak_bytes"] = peak()
    print(json.dumps(stats, indent=2))
    Path("private/benchmark.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
