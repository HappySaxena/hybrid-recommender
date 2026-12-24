"""Global time partitions and frozen training history."""
import numpy as np
import pandas as pd

PAIR = ["user_id", "parent_asin"]


def temporal_split(events):
    ordered = events.sort_values("timestamp", kind="stable", ignore_index=True)
    times = ordered.timestamp
    starts = np.flatnonzero(~times.duplicated())
    if times.isna().any() or len(starts) < 3:
        raise ValueError("Need at least three distinct valid timestamps")
    # Nearest cumulative boundaries, reserving at least one group per split.
    a = min(starts[1:-1], key=lambda i: abs(i - .8 * len(times)))
    b = min(starts[starts > a], key=lambda i: abs(i - .9 * len(times)))
    parts = dict(train=ordered.iloc[:a].copy(), validation=ordered.iloc[a:b].copy(),
                 test=ordered.iloc[b:].copy())
    if not times.iloc[a-1] < times.iloc[a] or not times.iloc[b-1] < times.iloc[b]:
        raise ValueError("Overlapping split boundaries")
    return parts


def mapping(values, name):
    ids = sorted(values.unique())
    return pd.DataFrame({values.name: ids, name: np.arange(len(ids), dtype="int32")})


def prepare(parts):
    train = parts["train"]
    users = mapping(train.user_id, "user_idx")
    items = mapping(train.parent_asin, "item_idx")
    catalogue = mapping(train.parent_asin, "catalogue_idx")
    history = pd.MultiIndex.from_frame(train[PAIR].drop_duplicates())
    for name, frame in parts.items():
        for lookup in (users, items, catalogue):
            key, idx = lookup.columns
            frame[idx] = frame[key].map(lookup.set_index(key)[idx]).fillna(-1).astype("int32")
        frame["cold_user"] = frame.user_idx.eq(-1)
        frame["cold_item"] = frame.item_idx.eq(-1)
        frame["warm"] = ~(frame.cold_user | frame.cold_item)
        frame["eligible"] = frame.catalogue_idx.ge(0)
        if name == "train":
            frame["seen_in_train"] = frame.duplicated(PAIR)
            continue
        frame["seen_in_train"] = pd.MultiIndex.from_frame(frame[PAIR]).isin(history)
        candidate = frame.is_positive.eq(1) & frame.eligible & ~frame.seen_in_train
        # First qualifying event per user/product within each evaluation window.
        frame["is_target"] = False
        frame.loc[candidate, "is_target"] = ~frame.loc[candidate].duplicated(PAIR)
    return dict(users=users, items=items, catalogue=catalogue,
                seen=train[PAIR].drop_duplicates())


def summarize(frame):
    stats = dict(rows=len(frame), users=frame.user_id.nunique(),
                 products=frame.parent_asin.nunique(), positive=int(frame.is_positive.sum()),
                 start=frame.timestamp.min().isoformat(), end=frame.timestamp.max().isoformat(),
                 repeated_pairs_excess=int(frame.duplicated(PAIR).sum()))
    if "is_target" in frame:
        u, i = frame.cold_user, frame.cold_item
        stats.update(cold_users=frame.loc[u, "user_id"].nunique(),
                     outside_products=frame.loc[i, "parent_asin"].nunique(),
                     outside_events=int(i.sum()), warm_events=int(frame.warm.sum()),
                     cold_user_only=int((u & ~i).sum()), cold_item_only=int((~u & i).sum()),
                     both_cold=int((u & i).sum()), seen_events=int(frame.seen_in_train.sum()),
                     seen_positive=int((frame.seen_in_train & frame.is_positive.eq(1)).sum()),
                     outside_positive=int((i & frame.is_positive.eq(1)).sum()),
                     targets=int(frame.is_target.sum()),
                     cold_user_targets=int((u & frame.is_target).sum()))
        stats["repeat_positive_excess"] = (stats["positive"] - stats["seen_positive"]
                                            - stats["outside_positive"] - stats["targets"])
    return stats

