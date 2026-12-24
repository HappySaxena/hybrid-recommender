"""Anonymous-session inference only. No pickles, user history or user factors."""
from collections import defaultdict
from math import sqrt
import json

import numpy as np
from scipy.sparse import csr_matrix, load_npz

from src.recommender import Hybrid
from src.recommender.fusion import validate


class Popular:
    def __init__(self, path):
        self.ids, self.titles = [], []
        counts = []
        with path.open(encoding="utf8") as stream:
            for line in stream:
                pid, title, count = json.loads(line)
                self.ids.append(pid)
                self.titles.append(title)
                counts.append(count)
        self.index = {p: i for i, p in enumerate(self.ids)}
        self.counts = np.array(counts, dtype=np.int32)
        self.order = np.argsort(-self.counts, kind="stable")

    def _history(self, user):
        if user is not None:
            raise ValueError("Only anonymous requests are supported")
        return [], []

    def result(self, i, score):
        return dict(parent_asin=self.ids[i], title=self.titles[i], score=float(score))

    def _popular(self, excluded, k):
        rows = []
        for i in self.order:
            if i not in excluded:
                rows.append(self.result(i, self.counts[i]))
                if len(rows) == k:
                    break
        return rows


class Text:
    def __init__(self, pop, features):
        self.pop, self.features = pop, features
        self.postings = features.T.tocsr()

    def _rank(self, weights, excluded, k):
        indices = sorted(weights)
        row = csr_matrix(([weights[i] for i in indices], indices, [0, len(indices)]),
                         shape=(1, len(self.pop.ids)), dtype=np.float32)
        profile = row @ self.features
        # Match sklearn's sparse float32 L2 normalization with double accumulation.
        norm = sqrt(sum(float(x * x) for x in profile.data))
        if not norm:
            return []
        profile.data[:] = profile.data.astype(np.float64) / norm
        scores = profile @ self.postings
        rows = []
        for j in np.lexsort((scores.indices, -scores.data)):
            i = scores.indices[j]
            if i not in excluded:
                rows.append(self.pop.result(i, scores.data[j]))
                if len(rows) == k:
                    break
        return rows


class Neighbours:
    def __init__(self, pop, similarity):
        self.pop, self.similarity = pop, similarity

    def _rank(self, seeds, excluded, k):
        scores = defaultdict(float)
        m = self.similarity
        for seed in seeds:
            a, b = m.indptr[seed:seed + 2]
            for j in range(a, b):
                i = m.indices[j]
                if i not in excluded:
                    scores[i] += m.data[j]
        best = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [dict(self.pop.result(i, scores[i]), source="item_cf") for i in best]


class SessionEngine(Hybrid):
    def __init__(self, directory):
        config = json.loads((directory / "ranking.json").read_text())
        self.weights, self.method, self.pool = config["weights"], config["method"], config["pool"]
        validate(self.weights, self.method, self.pool)
        pop = Popular(directory / "catalogue.jsonl")
        self.ids, self.users = pop.ids, {}
        features = load_npz(directory / "text.npz")
        similarity = load_npz(directory / "cf.npz")
        n = len(self.ids)
        if not n or len(pop.index) != n or features.shape[0] != n or similarity.shape != (n, n):
            raise ValueError("Inconsistent catalogue")
        self.models = dict(popularity=pop, content=Text(pop, features),
                           item_cf=Neighbours(pop, similarity), bpr=None)
