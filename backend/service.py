"""Read-only model adapters shared by all request threads."""
from functools import lru_cache
import hashlib
import json
from threading import BoundedSemaphore

from src.recommender import Hybrid
from src.recommender.fusion import SOURCES, fuse


def load_models(settings):
    import torch

    manifest = json.loads(settings.manifest.read_text())
    for name in [s + ".joblib" for s in SOURCES] + ["hybrid.json"]:
        with (settings.artifacts / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != manifest["files"]["artifacts/" + name]:
            raise ValueError(f"Unrecognized checkpoint: {name}")
    torch.set_num_threads(2)
    return Hybrid.load(settings.artifacts)


def public(row):
    return {"product_id": row["parent_asin"], "title": row["title"]}


def results(rows):
    return {"items": [dict(public(r), **{k: r[k] for k in
                      ("score", "scores", "contributions", "explanations")}) for r in rows]}


class Catalogue:
    def __init__(self, engine):
        self.engine = engine
        self.pop = engine.models["popularity"]
        self.slots = BoundedSemaphore(2)
        self.search = lru_cache(maxsize=64)(self._search)
        self.similar = lru_cache(maxsize=128)(self._similar)
        self.popular = engine.recommend(None, 10)

    def product(self, pid):
        if pid not in self.pop.index:
            raise LookupError
        return {"product_id": pid, "title": self.pop.titles[self.pop.index[pid]]}

    def _search(self, query, offset, limit):
        if not query:
            found = self.pop.ids
        else:
            found = [p for p, title in zip(self.pop.ids, self.pop.titles)
                     if query in title.casefold() or query in p.casefold()]
        return dict(total=len(found), offset=offset,
                    items=[self.product(p) for p in found[offset:offset + limit]])

    def recommend(self, preferences, k):
        likes, blocked = preferences
        if not blocked:
            return results(self.popular[:k])
        with self.slots:
            return results(self.engine.recommend(None, k, seeds=likes, blocked=blocked))

    def _similar(self, pid, k):
        self.product(pid)
        with self.slots:
            lists = self.engine.candidates(None, seeds=[pid])
        lists.pop("popularity", None)
        rows = fuse(lists, self.engine.weights, self.engine.method, self.engine.pool, k)
        for row in rows:
            row["explanations"] = [
                "Similar product text." if s == "content" else "Liked alongside this product."
                for s, value in row["contributions"].items() if value > 0]
        return results(rows)
