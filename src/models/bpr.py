"""Pairwise implicit feedback with sparse Adam updates."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baselines import Popularity


@dataclass(frozen=True)
class Config:
    embedding_dim: int = 64
    learning_rate: float = .001
    batch_size: int = 1024
    max_epochs: int = 30
    patience: int = 4
    l2: float = 1e-4
    seed: int = 42
    device: str = "auto"


class Triplets:
    """Sample uniform ranks among unobserved items without rejection loops."""
    def __init__(self, history):
        history = history.sorted_indices()
        n, m = history.shape
        counts = np.diff(history.indptr)
        rows = np.repeat(np.arange(n), counts)
        keep = (history.data >= 4) & (counts[rows] < m)
        self.users = rows[keep]
        self.items = history.indices[keep]
        self.available = m - counts[self.users]
        # Flatten (user,item) in row order. Removing each observed entry
        # shifts later positions one place left in the unobserved sequence.
        self.holes = rows * m + history.indices - np.arange(history.nnz)
        self.start = self.users * m - history.indptr[self.users]
        self.width = m

    def draw(self, rng):
        ranks = self.start + rng.integers(self.available)
        unseen = (ranks + np.searchsorted(self.holes, ranks, side="right")) % self.width
        triples = np.column_stack((self.users, self.items, unseen))
        rng.shuffle(triples)
        return triples


def bpr_loss(u, pos, other, l2):
    margin = (u * (pos - other)).sum(dim=1)
    penalty = (u.square() + pos.square() + other.square()).sum(dim=1)
    return (-F.logsigmoid(margin) + l2 * penalty).mean()


class Factors(nn.Module):
    def __init__(self, shape, dim):
        super().__init__()
        self.users = nn.Embedding(shape[0], dim, sparse=True)
        self.items = nn.Embedding(shape[1], dim, sparse=True)
        for tensor in self.parameters():
            nn.init.normal_(tensor, std=.01)

    def forward(self, triples, l2):
        u, pos, other = triples.unbind(1)
        return bpr_loss(self.users(u), self.items(pos), self.items(other), l2)


class BPR(Popularity):
    def __init__(self, config=Config()):
        self.config = config

    def fit(self, train, catalogue, products, validation=None):
        from .train_bpr import optimize

        super().fit(train, catalogue, products)
        samples = Triplets(self.history)
        self.active_users = np.bincount(samples.users, minlength=len(self.users)) > 0
        self.active_items = np.bincount(samples.items, minlength=len(self.ids)) > 0
        optimize(self, samples, validation)
        return self

    def recommend(self, user_id, k=10):
        return next(self.recommend_many([user_id], k))

    def recommend_many(self, user_ids, k=10, batch_size=128):
        for start in range(0, len(user_ids), batch_size):
            yield from self._batch(user_ids[start:start + batch_size], k)

    @torch.no_grad()
    def _batch(self, users, k):
        results = [[] for _ in users]
        if k <= 0:
            return results
        active = []
        for i, user in enumerate(users):
            idx = self.users.get(user)
            if idx is None or not self.active_users[idx]:
                results[i] = [dict(r, source="popularity") for r in super().recommend(user, k)]
            else:
                active.append((i, idx))
        if not active:
            return results
        factors = self.net.items.weight
        rows = [idx for _, idx in active]
        scores = self.net.users.weight[rows] @ factors.T
        scores[:, torch.as_tensor(~self.active_items, device=scores.device)] = -torch.inf
        for j, (i, _) in enumerate(active):
            seen, _ = self._history(users[i])
            scores[j, seen.tolist()] = -torch.inf
        # Include the complete boundary tie before deterministic ID ordering.
        threshold = scores.topk(min(k, len(self.ids)), dim=1).values[:, -1:]
        matches = (scores >= threshold) & scores.isfinite()
        row, col = matches.nonzero(as_tuple=True)
        values = scores[row, col].cpu().tolist()
        for j, item, score in zip(row.cpu().tolist(), col.cpu().tolist(), values):
            results[active[j][0]].append(dict(self._result(item, score), source="bpr"))
        for i, _ in active:
            results[i] = sorted(results[i], key=lambda r: (-r["score"], r["parent_asin"]))[:k]
        return results

