"""Macro ranking metrics for users with eligible positive targets."""
from math import log2

import numpy as np
import pandas as pd


def ranking_metrics(ranked, targets, k):
    if k < 1 or not targets:
        raise ValueError("Need positive k and nonempty targets")
    ranked = ranked[:k]
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate recommendation")
    hits = [i for i, item in enumerate(ranked) if item in targets]
    dcg = sum(1 / log2(i + 2) for i in hits)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(targets))))
    return len(hits) / k, len(hits) / len(targets), dcg / ideal


def coverage(recommended, catalogue):
    return len(set(recommended).intersection(catalogue)) / len(catalogue)


def evaluate(model, validation, k=10, observer=None):
    targets = validation.loc[validation.is_target].groupby("user_id").parent_asin.agg(set)
    metrics = {name: [] for name in ("warm", "cold", "all")}
    shown = {name: set() for name in metrics}
    users = targets.index.tolist()
    batches = (model.recommend_many(users, k) if hasattr(model, "recommend_many")
               else (model.recommend(u, k) for u in users))
    for (user, relevant), results in zip(targets.items(), batches, strict=True):
        group = "warm" if user in model.users else "cold"
        if observer is not None:
            observer(group, results)
        ids = [r["parent_asin"] for r in results]
        values = ranking_metrics(ids, relevant, k)
        for name in (group, "all"):
            metrics[name].append(values)
            shown[name].update(ids)
    rows = []
    for name, values in metrics.items():
        if values:
            precision, recall, ndcg = np.mean(values, axis=0)
            rows.append(dict(model=type(model).__name__, segment=name, k=k,
                             users=len(values), precision=precision, recall=recall,
                             ndcg=ndcg, distinct=len(shown[name]),
                             coverage=coverage(shown[name], model.ids)))
    return pd.DataFrame(rows)
