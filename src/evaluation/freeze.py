"""Lock validation choices before reading any test rows."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ART = Path("artifacts")
DATA = Path("data/processed")
OUT = Path("results")
LOCK = OUT / "freeze.json"
SOURCES = ("popularity", "content", "item_cf", "bpr")
FILES = [ART / f"{s}.joblib" for s in SOURCES] + [
    ART / "hybrid.json", DATA / "split_config.json", DATA / "products.parquet",
    DATA / "catalogue.parquet", DATA / "train.parquet"]


def fingerprints():
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}


def variants(config):
    result = {"hybrid": config}
    weights = config["weights"]
    for removed in SOURCES:
        reduced = {s: 0 if s == removed else w / (1 - weights[removed])
                   for s, w in weights.items()}
        result["without_" + removed] = dict(config, weights=reduced)
    return result


def freeze():
    OUT.mkdir(exist_ok=True)
    ranking = json.loads((ART / "hybrid.json").read_text())["ranking"]
    grid = pd.read_csv(ART / "hybrid_grid.csv")
    best = grid.loc[grid.warm_ndcg.idxmax()]
    expected = dict(method=best.method, pool=int(best.pool),
                    weights={s: float(best[s]) for s in SOURCES})
    if ranking != expected or ranking != dict(method="rrf", pool=10, weights=dict(
            popularity=.125, content=.25, item_cf=.5, bpr=.125)):
        raise ValueError("Expected the Phase 3 selection")
    manifest = dict(files=fingerprints(), variants=variants(ranking), ks=[5, 10, 20],
                    rrf_offset=60, split=json.loads((DATA / "split_config.json").read_text()),
                    cf=dict(top_k=50, min_support=2, shrinkage=10),
                    bpr=json.loads((ART / "bpr_stats.json").read_text())["config"],
                    epoch=4, popularity="distinct positive users",
                    content="Phase 2 fitted TF-IDF title description categories")
    with LOCK.open("x") as stream:
        json.dump(manifest, stream, indent=2)


if __name__ == "__main__":
    freeze()
