"""Score the fixed Phase 1C targets without fitting or selecting anything."""
from collections import Counter
from dataclasses import asdict
import json
from math import ceil

import numpy as np
import pandas as pd
import torch

from src.recommender import Hybrid
from src.recommender.experiment import diversity, ids
from src.recommender.fusion import fuse
from .benchmark import benchmark, hardware
from .freeze import DATA, LOCK, OUT, SOURCES, fingerprints
from .metrics import METRICS, accuracy, band, eligibility, summarize


def load_locked():
    lock = json.loads(LOCK.read_text())
    if fingerprints() != lock["files"]:
        raise ValueError("Frozen inputs changed")
    engine = Hybrid.load()
    cf, bpr = engine.models["item_cf"], engine.models["bpr"]
    if (any(getattr(cf, k) != v for k, v in lock["cf"].items())
            or asdict(bpr.config) != lock["bpr"] or bpr.best_epoch != lock["epoch"]):
        raise ValueError("Unexpected checkpoint settings")
    return lock, engine


def retrieve(engine, user, lock, targets, group, diagnostics, examples):
    limit = max(lock["ks"])
    native = engine.candidates(user)
    ranked = {s: ids(m.recommend(user, limit)) for s, m in engine.models.items()}
    for name, config in lock["variants"].items():
        rows = fuse(native, **config, k=limit)
        ranked[name] = ids(rows)
        if name == "hybrid" and user is not None:
            union = set().union(*(ids(v) for v in native.values()))
            hit = next((i for i, r in enumerate(rows[:10], 1) if r["parent_asin"] in targets), 0)
            reason = "hit" if hit else "displaced" if targets & union else "unretrieved"
            diagnostics[reason] += 1
            if reason not in examples:
                example = rows[hit - 1 if hit else 0]
                examples[reason] = dict(band=group, hit_rank=hit, union_size=len(union),
                    examined_rank=hit or 1, sources=example["scores"],
                    contributions=example["contributions"], score=example["score"],
                    target_likes=sorted(int(engine.models["popularity"].counts[
                        engine.models["popularity"].index[p]]) for p in targets))
    pop = engine.models["popularity"]
    seen = set(pop._history(user)[0])
    for items in ranked.values():
        if len(set(items)) != len(items) or any(pop.index[p] in seen for p in items):
            raise ValueError("Duplicate or previously seen result")
    return ranked


def measure(name, k, rankings, targets, bands, zero, head, content):
    records = []
    cold_stats = None
    for user, relevant in targets.items():
        key = user if bands[user] != "cold" else None
        if key is not None or cold_stats is None:
            items = rankings[key][name][:k]
            share = len(head.intersection(items)) / len(items) if items else np.nan
            stats = (items, diversity(items, content), len(items), share)
            if key is None:
                cold_stats = stats
        else:
            stats = cold_stats
        items = stats[0]
        subset = relevant & zero
        restricted = accuracy(items, subset, k) if subset else (np.nan,) * 5
        records.append((bands[user], len(relevant), items, *accuracy(items, relevant, k),
                        *stats[1:], len(subset), *restricted))
    columns = ["band", "targets", "items_shown", *METRICS, "zero_count",
               *["zero_" + c for c in METRICS[:5]]]
    yield from summarize(pd.DataFrame(records, columns=columns), name, k, len(content.ids))


def run():
    torch.set_num_threads(2)
    lock, engine = load_locked()
    system = hardware()
    pop, content = engine.models["popularity"], engine.models["content"]
    test = pd.read_parquet(DATA / "test.parquet")
    if test.timestamp.min() < pd.Timestamp(lock["split"]["test_start_inclusive"]):
        raise ValueError("Test boundary mismatch")
    info = eligibility(test)
    selected = test[test.is_target]
    targets = selected.groupby("user_id").parent_asin.agg(set).to_dict()
    groups = {"warm": [u for u in targets if u in engine.users],
              "cold": [u for u in targets if u not in engine.users]}
    meta = pd.read_parquet(DATA / "products.parquet", columns=["parent_asin", "has_metadata"])
    missing = set(meta.loc[~meta.has_metadata, "parent_asin"])
    zero = {p for i, p in enumerate(engine.ids) if not pop.counts[i]}
    head = {engine.ids[i] for i in pop.order[:ceil(len(engine.ids) / 100)]}
    info.update(catalogue=len(engine.ids), missing_metadata=len(missing.intersection(engine.ids)),
                empty_vectors=int((np.diff(content.features.indptr) == 0).sum()),
                missing_targets=int(selected.parent_asin.isin(missing).sum()),
                head_target_share=selected.parent_asin.isin(head).mean(),
                zero_like_items=len(zero), zero_like_targets=int(selected.parent_asin.isin(zero).sum()))
    print(info, flush=True)
    benchmark(engine, groups)
    diagnostics, examples = Counter(), {}
    rankings = {None: retrieve(engine, None, lock, set(), "cold", diagnostics, examples)}
    bands = dict.fromkeys(groups["cold"], "cold")
    for u in groups["warm"]:
        bands[u] = band(True, int((pop._history(u)[1] >= 4).sum()))
        rankings[u] = retrieve(engine, u, lock, targets[u], bands[u], diagnostics, examples)
    info.update(warm_outcomes=diagnostics, examples=examples, hardware=system)
    (OUT / "analysis.json").write_text(json.dumps(info, indent=2))
    print(diagnostics, flush=True)
    rows = []
    for name in (*SOURCES, *lock["variants"]):
        for k in lock["ks"]:
            rows.extend(measure(name, k, rankings, targets, bands, zero, head, content))
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    run()
