"""Use the shared training catalogue as the eligibility boundary."""
import json
from pathlib import Path

from .fusion import SOURCES, fuse, validate


class Hybrid:
    def __init__(self, popularity, content, item_cf, bpr, weights=None, method="minmax", pool=20):
        self.weights = dict.fromkeys(SOURCES, .25) if weights is None else dict(weights)
        validate(self.weights, method, pool)
        self.method, self.pool = method, pool
        self.models = dict(zip(SOURCES, (popularity, content, item_cf, bpr)))
        self.users, self.ids = popularity.users, popularity.ids
        for model in (content, item_cf, bpr):
            if (model.ids != self.ids or model.users != self.users or
                    (model.history != popularity.history).nnz):
                raise ValueError("Rebuild models on the same training data")

    @classmethod
    def load(cls, directory=Path("artifacts"), **config):
        from src.models import BPR, Content, ItemCF, Popularity
        directory = Path(directory)
        if not config:
            config = json.loads((directory / "hybrid.json").read_text())["ranking"]
        classes = (Popularity, Content, ItemCF, BPR)
        return cls(*(model.load(directory / f"{name}.joblib")
                     for name, model in zip(SOURCES, classes)), **config)

    def candidates(self, user_id, seeds=(), pool=None, blocked=()):
        n = self.pool if pool is None else pool
        pop, content, cf, bpr = self.models.values()
        seen, ratings = pop._history(user_id)
        likes = {i: float(r - 3) for i, r in zip(seen, ratings) if r >= 4}
        extra = {pop.index[p] for p in seeds if p in pop.index}
        for i in sorted(extra):
            likes.setdefault(i, 1.)
        extra.update(pop.index[p] for p in blocked if p in pop.index)
        excluded = set(seen) | extra
        lists = {"popularity": pop._popular(excluded, n)}
        if any(content.features.indptr[i + 1] > content.features.indptr[i] for i in likes):
            lists["content"] = [r for r in content._rank(likes, excluded, n) if r["score"] > 0]
        if likes:
            lists["item_cf"] = cf._rank(likes, excluded, n)
        if user_id in self.users and bpr.active_users[self.users[user_id]]:
            lists["bpr"] = [r for r in bpr.recommend(user_id, n + len(extra))
                            if r["source"] == "bpr" and pop.index[r["parent_asin"]] not in excluded][:n]
        if user_id not in self.users and (lists.get("content") or lists.get("item_cf")):
            del lists["popularity"]
        return lists

    def recommend(self, user_id, k=10, seeds=(), blocked=()):
        lists = self.candidates(user_id, seeds, blocked=blocked)
        weights = self.weights
        if not any(weights[s] and rows for s, rows in lists.items()):
            # A custom configuration can disable every available source.
            # Preserve seeded personalization, then fall back to popularity.
            available = [s for s, rows in lists.items() if rows]
            if not available:
                return []
            weights = {s: float(s in available) / len(available) for s in SOURCES}
        return fuse(lists, weights, self.method, self.pool, k)
