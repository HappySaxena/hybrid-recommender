"""Macro user metrics, including empty lists and empty cohorts."""
from math import nan

import numpy as np
import pandas as pd

from src.models.evaluation import ranking_metrics

BANDS = ("cold", "known_zero", "1-4", "5-19", "20+")
SEGMENTS = ("all", "warm", *BANDS, "warm_item", "cold_item", "zero_like_item")
METRICS = ("precision", "recall", "ndcg", "hit_rate", "mrr", "diversity", "length", "head_share")


def band(known, positives):
    if not known:
        return "cold"
    if not positives:
        return "known_zero"
    return "1-4" if positives < 5 else "5-19" if positives < 20 else "20+"


def accuracy(items, relevant, k):
    p, r, n = ranking_metrics(items, relevant, k)
    rank = next((i for i, pid in enumerate(items[:k], 1) if pid in relevant), None)
    return p, r, n, int(rank is not None), 1 / rank if rank else 0.


def summarize(frame, model, k, catalogue_size):
    for segment in SEGMENTS:
        if segment in ("all", "warm_item"):
            part = frame
        elif segment == "warm":
            part = frame[frame.band != "cold"]
        elif segment == "cold_item":
            part = frame.iloc[:0]  # Training-only catalogue.
        elif segment == "zero_like_item":
            part = frame[frame.zero_count > 0].copy()
            for col in METRICS[:5]:
                part[col] = part["zero_" + col]
            part["targets"] = part.zero_count
        else:
            part = frame[frame.band == segment]
        distinct = len(set().union(*part.items_shown))
        values = {col: part[col].mean() if len(part) else nan for col in METRICS}
        yield dict(model=model, k=k, segment=segment, users=len(part),
                   targets=part.targets.sum(), diversity_users=part.diversity.count(),
                   coverage=distinct / catalogue_size if len(part) else nan, **values)


def eligibility(test):
    pos = test[test.is_positive.eq(1)]
    pairs = pos.drop_duplicates(["user_id", "parent_asin"])
    targets = test[test.is_target]
    if (targets.cold_item.any() or not targets.eligible.all() or targets.seen_in_train.any()
            or len(targets) != (pairs.eligible & ~pairs.seen_in_train).sum()):
        raise ValueError("Unexpected target policy")
    return dict(test_users=test.user_id.nunique(), positive_users=pos.user_id.nunique(),
                excluded_no_positive=test.user_id.nunique() - pos.user_id.nunique(),
                excluded_positive_users=pos.user_id.nunique() - targets.user_id.nunique(),
                positive_events=len(pos), duplicate_positive_events=len(pos) - len(pairs),
                outside_pairs=int((~pairs.eligible).sum()),
                seen_pairs=int((pairs.eligible & pairs.seen_in_train).sum()),
                users=targets.user_id.nunique(), targets=len(targets),
                eligible_cold_items=0, distinct_target_products=targets.parent_asin.nunique())
