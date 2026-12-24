"""Read the two archives without retaining review prose."""
import gzip
import hashlib
import html
import json

import pandas as pd


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def identifier(value):
    return value.strip() if isinstance(value, str) else ""


def clean_reviews(rows):
    required = ["user_id", "parent_asin", "rating", "timestamp"]
    columns = set()
    seen = set()
    events = []
    duplicates = 0
    for row in rows:
        columns.update(row)
        # Compare complete source records before discarding text and variant fields.
        key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        events.append(tuple(row.get(field) for field in required))
    missing = set(required) - columns
    if missing:
        raise ValueError(f"Missing review columns {sorted(missing)}")
    frame = pd.DataFrame(events, columns=required)
    del events, seen
    for field in required[:2]:
        frame[field] = frame[field].map(identifier)
    for field in required[2:]:
        frame[field] = pd.to_numeric(
            frame[field].map(lambda x: None if isinstance(x, bool) else x),
            errors="coerce",
        )
    ms = frame.timestamp
    frame["timestamp"] = pd.to_datetime(ms.where(ms.mod(1).eq(0)), unit="ms",
                                        utc=True, errors="coerce")
    invalid = pd.DataFrame({
        "user_id": frame.user_id.eq(""),
        "parent_asin": frame.parent_asin.eq(""),
        "rating": ~frame.rating.between(1, 5),
        "timestamp": frame.timestamp.isna(),
    })
    bad = invalid.any(axis=1)
    stats = dict(raw_reviews=len(frame) + duplicates, exact_duplicates=duplicates,
                 invalid_rows=int(bad.sum()), invalid_fields=invalid.sum().to_dict())
    frame = frame.loc[~bad].copy()
    frame["is_positive"] = frame.rating.ge(4).astype("int8")
    return frame.sort_values("timestamp", kind="stable", ignore_index=True), stats


def clean_text(value):
    if isinstance(value, list):
        return " ".join(filter(None, map(clean_text, value)))
    return " ".join(html.unescape(value).split()) if isinstance(value, str) else ""


def clean_products(rows, reviewed):
    fields = ["title", "description", "categories"]
    products = []
    columns = set()
    for row in rows:
        columns.update(row)
        products.append((identifier(row.get("parent_asin")),
                         *(clean_text(row.get(field)) for field in fields)))
    if "parent_asin" not in columns:
        raise ValueError("Missing metadata parent_asin")
    meta = pd.DataFrame(products, columns=["parent_asin", *fields])
    valid = meta.loc[meta.parent_asin.ne("")]
    universe = pd.Index(reviewed).union(pd.Index(valid.parent_asin)).unique()
    table = valid.set_index("parent_asin", verify_integrity=True).reindex(universe)
    table["has_metadata"] = table.index.isin(valid.parent_asin)
    table = table.fillna("").rename_axis("parent_asin").reset_index()
    return table, dict(raw_products=len(meta), invalid_metadata_ids=len(meta) - len(valid))

