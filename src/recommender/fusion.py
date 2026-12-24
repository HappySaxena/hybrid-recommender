"""Deterministic fusion of native, best-first candidate lists."""
from math import isclose, isfinite

SOURCES = ("popularity", "content", "item_cf", "bpr")
REASONS = {
    "popularity": "Popular among users.",
    "content": "Similar to a product you liked.",
    "item_cf": "Liked by users who also liked products you liked.",
    "bpr": "Strong collaborative preference score.",
}


def validate(weights, method, pool):
    if (set(weights) != set(SOURCES) or
            any(not isfinite(w) or w < 0 for w in weights.values()) or
            not isclose(sum(weights.values()), 1)):
        raise ValueError("Supply four finite nonnegative weights summing to one")
    if method not in ("minmax", "rrf") or not isinstance(pool, int) or pool < 1:
        raise ValueError("Expected minmax or rrf and a positive integer pool")


def fuse(lists, weights, method, pool, k=10):
    validate(weights, method, pool)
    merged = {}
    active = 0.
    for name in SOURCES:
        rows = {}
        for row in lists.get(name, ()):
            score = row.get("score")
            if row.get("source", name) == name and score is not None and isfinite(score):
                rows.setdefault(row["parent_asin"], row)
            if len(rows) == pool:
                break
        if not rows or not weights[name]:
            continue
        active += weights[name]
        scores = [row["score"] for row in rows.values()]
        low, high = min(scores), max(scores)
        for rank, (pid, row) in enumerate(rows.items(), 1):
            raw = row["score"]
            value = (raw - low) / (high - low) if high > low else 1.
            if method == "rrf":
                value = 1 / (60 + rank)
            if pid not in merged:
                merged[pid] = dict(parent_asin=pid, title=row.get("title", ""),
                                   scores={}, contributions={}, score=0.)
            item = merged[pid]
            item["scores"][name] = raw
            item["contributions"][name] = weights[name] * value
    for item in merged.values():
        parts = item["contributions"]
        for name in parts:
            parts[name] /= active
        item["score"] = sum(parts.values())
        reasons = []
        for source, contribution in parts.items():
            if contribution <= 0:
                continue
            raw = item["scores"][source]
            if source == "bpr" and raw <= 0:
                reasons.append("Ranked among your top collaborative predictions.")
            elif raw > 0:
                reasons.append(REASONS[source])
        if not reasons:
            if item["score"] == 0:
                reasons.append("Selected by product ID among tied zero scores.")
            else:
                reasons.append("Included by catalogue fallback with no recorded likes.")
        item["explanations"] = reasons
    return sorted(merged.values(), key=lambda x: (-x["score"], x["parent_asin"]))[:max(k, 0)]
