"""Run from the repository root with python -m src.preprocessing."""
import json
from pathlib import Path

from .clean import clean_products, clean_reviews, records
from .split import PAIR, prepare, summarize, temporal_split


def run(raw, out):
    events, stats = clean_reviews(records(raw / "All_Beauty.jsonl.gz"))
    products, metadata = clean_products(records(raw / "meta_All_Beauty.jsonl.gz"),
                                        events.parent_asin.unique())
    missing = products.loc[~products.has_metadata, "parent_asin"]
    stats.update(metadata, cleaned=summarize(events), missing_products=len(missing),
                 missing_events=int(events.parent_asin.isin(missing).sum()),
                 same_time_excess=int(events.duplicated(PAIR + ["timestamp"]).sum()))
    parts = temporal_split(events)
    tables = prepare(parts)
    stats["splits"] = {name: summarize(frame) for name, frame in parts.items()}
    config = dict(fractions=[.8, .1, .1], timezone="UTC", unknown_id=-1,
                  validation_start_inclusive=stats["splits"]["validation"]["start"],
                  test_start_inclusive=stats["splits"]["test"]["start"],
                  history="train only", positive_min=4,
                  boundary="nearest cumulative timestamp group start, earlier on ties")
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in dict(**parts, **tables, products=products).items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    for name, data in [("split_config", config), ("statistics", stats)]:
        (out / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run(Path("data/raw"), Path("data/processed"))
