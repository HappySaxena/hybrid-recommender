"""Validation only. Run from repository root after Phase 2."""
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.models.evaluation import ranking_metrics
from .engine import Hybrid
from .fusion import SOURCES, fuse

POOLS = (10, 30)
OUT = Path("artifacts")


def ids(rows):
    return tuple(r["parent_asin"] for r in rows)


def search(cache, targets):
    # Outside the largest union a target earns zero under every configuration.
    possible = [u for u, lists in cache.items()
                if any(targets[u].intersection(ids(rows)) for rows in lists.values())]
    records = []
    for pool, method in product(POOLS, ("minmax", "rrf")):
        for units in product(range(1, 6), repeat=4):
            if sum(units) != 8:
                continue
            weights = dict(zip(SOURCES, (v / 8 for v in units)))
            total = sum(ranking_metrics(ids(fuse(cache[u], weights, method, pool)),
                                        targets[u], 10)[2] for u in possible)
            records.append(dict(pool=pool, method=method, **weights,
                                warm_ndcg=total / len(cache)))
    grid = pd.DataFrame(records)
    grid.to_csv(OUT / "hybrid_grid.csv", index=False)
    best = records[grid.warm_ndcg.idxmax()]
    return dict(pool=best["pool"], method=best["method"],
                weights={s: best[s] for s in SOURCES})


def diversity(items, content):
    # Mean pairwise cosine distance on nonempty TF-IDF vectors.
    x = content.features[[content.index[p] for p in items]]
    n = int((np.diff(x.indptr) > 0).sum())
    if n < 2:
        return np.nan
    gram = (x @ x.T).toarray()
    return 1 - float(np.triu(gram, 1).sum()) * 2 / (n * (n - 1))


def evaluate(name, warm_lists, cold_list, targets, content):
    rows = []
    shown = {"warm": set(), "cold": set()}
    cold_div = diversity(cold_list, content)
    for user, relevant in targets.items():
        warm = user in warm_lists
        items = warm_lists[user] if warm else cold_list
        group = "warm" if warm else "cold"
        shown[group].update(items)
        div = diversity(items, content) if warm else cold_div
        rows.append((group, *ranking_metrics(items, relevant, 10), div))
    frame = pd.DataFrame(rows, columns=["segment", "precision", "recall", "ndcg", "diversity"])
    for group in ("warm", "cold", "all"):
        subset = frame if group == "all" else frame[frame.segment == group]
        unique = shown["warm"] | shown["cold"] if group == "all" else shown[group]
        yield dict(model=name, segment=group, users=len(subset),
                   coverage=len(unique) / len(content.ids),
                   diversity_users=int(subset.diversity.count()),
                   **subset.mean(numeric_only=True).to_dict())


def run():
    torch.set_num_threads(2)
    engine = Hybrid.load(pool=max(POOLS))
    validation = pd.read_parquet("data/processed/validation.parquet")
    targets = validation[validation.is_target].groupby("user_id").parent_asin.agg(set).to_dict()
    warm = [u for u in targets if u in engine.users]
    cold = [u for u in targets if u not in engine.users]
    cache = {u: engine.candidates(u) for u in warm}
    fallback = engine.candidates(cold[0])
    print("Candidates ready", len(cache), flush=True)
    config = search(cache, targets)
    print(config, flush=True)
    engine.pool = config["pool"]
    engine.method = config["method"]
    engine.weights = config["weights"]
    content = engine.models["content"]
    reports = []
    for name, model in engine.models.items():
        ranked = {u: ids(model.recommend(u)) for u in warm}
        reports.extend(evaluate(name, ranked, ids(model.recommend(cold[0])), targets, content))
    variants = {"hybrid": config, "equal": dict(config, weights=dict.fromkeys(SOURCES, .25))}
    for removed in SOURCES:
        weights = config["weights"]
        reduced = {s: 0 if s == removed else w / (1 - weights[removed])
                   for s, w in weights.items()}
        variants["without_" + removed] = dict(config, weights=reduced)
    for name, params in variants.items():
        ranked = {u: ids(fuse(cache[u], **params)) for u in warm}
        reports.extend(evaluate(name, ranked, ids(fuse(fallback, **params)), targets, content))
    pd.DataFrame(reports).to_csv(OUT / "hybrid_validation.csv", index=False)
    latency = {}
    for group, users in (("warm", warm), ("cold", cold)):
        times = []
        for u in users[:200]:
            start = perf_counter()
            engine.recommend(u)
            times.append((perf_counter() - start) * 1000)
        latency[group] = dict(zip(("median", "p95"), np.percentile(times, [50, 95]).tolist()))
    stats = dict(ranking=config, latency_ms=latency, warm_users=len(warm),
                 cold_users=len(cold), warm_union_hits=sum(
                     any(targets[u].intersection(ids(rows[:engine.pool])) for rows in lists.values())
                     for u, lists in cache.items()),
                 warm_top10_hits=sum(bool(targets[u].intersection(ids(fuse(lists, **config))))
                                     for u, lists in cache.items()))
    (OUT / "hybrid.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
