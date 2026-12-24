"""Benchmark single calls with all models resident."""
import os
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import psutil
import torch

from .freeze import ART, OUT, SOURCES


def benchmark(engine, groups):
    cf = pd.read_csv(ART / "cf_validation.csv").iloc[0]
    bpr = pd.read_csv(ART / "bpr_validation.csv")
    chosen = bpr[(bpr.dim == 32) & (bpr.segment == "warm")].iloc[0]
    times = {"item_cf": cf.fit_seconds, "bpr": chosen.fit_seconds}
    sizes = {s: (ART / f"{s}.joblib").stat().st_size for s in SOURCES}
    sizes["hybrid"] = sum(sizes.values()) + (ART / "hybrid.json").stat().st_size
    rows = []
    for name, model in dict(engine.models, hybrid=engine).items():
        for group, users in groups.items():
            for u in users[:10]:
                model.recommend(u, 10)
            elapsed = []
            for u in users[:200]:
                start = perf_counter_ns()
                model.recommend(u, 10)
                elapsed.append((perf_counter_ns() - start) / 1e6)
            p50, p95 = np.percentile(elapsed, [50, 95])
            rows.append(dict(model=name, segment=group, users=len(elapsed),
                             p50_ms=p50, p95_ms=p95, bytes=sizes[name],
                             fit_seconds=times.get(name),
                             train_seconds=chosen.training_seconds if name == "bpr" else None))
    pd.DataFrame(rows).to_csv(OUT / "benchmark.csv", index=False)


def hardware():
    return dict(cpu=platform.processor(), os=platform.platform(), cores=psutil.cpu_count(False),
                logical=os.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                torch_threads=torch.get_num_threads(), torch=torch.__version__,
                python=platform.python_version(), rss_bytes=psutil.Process().memory_info().rss)
