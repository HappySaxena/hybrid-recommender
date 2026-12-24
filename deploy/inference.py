"""Execute inside a separate container using the same read-only local bundle."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from backend.bundle import provision
from backend.compact import SessionEngine


def run():
    with TemporaryDirectory() as temp:
        provision(Path(temp))
        engine = SessionEngine(Path(temp))
        pop = engine.models["popularity"]
        report = {}
        for label, count in (("empty", 0), ("single", 1), ("five", 5)):
            times = []
            for i in range(210):
                seeds = [pop.ids[j] for j in pop.order[i:i + count]]
                start = perf_counter()
                engine.recommend(None, 10, seeds)
                if i >= 10:
                    times.append((perf_counter() - start) * 1000)
            report[label] = dict(zip(("p50_ms", "p95_ms"), np.percentile(times, [50, 95]).tolist()))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
