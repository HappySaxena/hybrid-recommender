"""Run the validation grid and benchmark the selected fitted model."""
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from . import Content, ItemCF, Popularity
from .evaluation import evaluate


def measure(model, validation):
    fills = {"warm": [], "cold": []}

    def observe(group, results):
        fills[group].append(sum(r["source"] == "popularity" for r in results))

    report = evaluate(model, validation, observer=observe)
    fills["all"] = fills["warm"] + fills["cold"]
    for i, segment in report.segment.items():
        counts = np.array(fills[segment])
        report.loc[i, ["full", "partial", "fallback_slots"]] = [
            np.mean(counts == 10), np.mean((counts > 0) & (counts < 10)), counts.mean()/10]
    return report


def benchmark(model, validation):
    result = {}
    for cold, label in [(False, "warm"), (True, "cold")]:
        users = validation.loc[validation.is_target & validation.cold_user.eq(cold),
                               "user_id"].unique()[:1000]
        samples = []
        for user in users:
            start = perf_counter()
            model.recommend(user)
            samples.append((perf_counter() - start) * 1000)
        result[label + "_ms_p50_p95"] = np.percentile(samples, [50, 95]).tolist()
    return result


def run(data=Path("data/processed"), out=Path("artifacts")):
    train, catalogue, products, validation = [
        pd.read_parquet(data / f"{name}.parquet")
        for name in ("train", "catalogue", "products", "validation")]
    if train.timestamp.max() >= validation.timestamp.min():
        raise ValueError("Overlapping training and validation windows")
    reports = []
    best_score = -1
    for top_k, support, shrink in product((5, 50), (1, 2), (0, 10)):
        params = dict(top_k=top_k, min_support=support, shrinkage=shrink)
        start = perf_counter()
        model = ItemCF(**params).fit(train, catalogue, products)
        elapsed = perf_counter() - start
        report = measure(model, validation).assign(**params, fit_seconds=elapsed)
        reports.append(report)
        score = report.loc[report.segment.eq("warm"), "ndcg"].item()
        if score > best_score:
            best_score, best, selected = score, model, report
    grid = pd.concat(reports, ignore_index=True)
    grid.to_csv(out / "cf_grid.csv", index=False)
    path = out / "item_cf.joblib"
    sparse_path = out / "neighbours.npz"
    best.save(path)
    save_npz(sparse_path, best.similarity)
    loaded = ItemCF.load(path)
    x = loaded.positive
    stats = dict(shape=x.shape, positives=x.nnz, sparsity=1-x.nnz/np.prod(x.shape),
                 multi_positive_users=int((np.diff(x.indptr) >= 2).sum()),
                 support_histogram=loaded.support_histogram,
                 edges=loaded.similarity.nnz,
                 isolated=int((np.diff(loaded.similarity.indptr) == 0).sum()),
                 model_bytes=path.stat().st_size, sparse_bytes=sparse_path.stat().st_size,
                 **benchmark(loaded, validation))
    (out / "cf_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats, flush=True)
    comparisons = [selected]
    for cls in (Popularity, Content):
        baseline = cls.load(out / f"{cls.__name__.lower()}.joblib")
        if baseline.ids != loaded.ids or baseline.users != loaded.users or (
                baseline.history != loaded.history).nnz:
            raise ValueError("Rebuild Phase 2A artifacts on this training split")
        comparisons.append(evaluate(baseline, validation))
    pd.concat(comparisons, ignore_index=True).to_csv(out / "cf_validation.csv", index=False)


if __name__ == "__main__":
    run()
