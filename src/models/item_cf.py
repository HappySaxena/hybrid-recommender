"""Item cosine on binary positive reviews, bounded by blocks of source items."""
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix, vstack

from .baselines import Popularity


def neighbours(positive, top_k, min_support, shrinkage, block_size):
    """Return directed top neighbours and unordered support counts before pruning."""
    by_item = positive.T.tocsr()
    counts = np.diff(by_item.indptr).astype(float)
    blocks = []
    histogram = Counter()
    for start in range(0, len(counts), block_size):
        overlap = (by_item[start:start + block_size] @ positive).tocoo()
        row, col, support = overlap.row, overlap.col, overlap.data
        source = row + start
        histogram.update(support[source < col].tolist())
        keep = (source != col) & (support >= min_support)
        row, col, support = row[keep], col[keep], support[keep]
        cosine = support / np.sqrt(counts[row + start] * counts[col])
        score = cosine * (support / (support + shrinkage))

        # Ascending item index resolves ties. Trim each sorted row separately.
        order = np.lexsort((col, -score, row))
        sizes = np.bincount(row, minlength=overlap.shape[0])
        offsets = np.cumsum(sizes) - sizes
        chosen = order[np.arange(len(order)) - np.repeat(offsets, sizes) < top_k]
        blocks.append(csr_matrix((score[chosen], (row[chosen], col[chosen])),
                                 shape=overlap.shape))
    return vstack(blocks, format="csr"), dict(sorted(histogram.items()))


class ItemCF(Popularity):
    def __init__(self, top_k=20, min_support=1, shrinkage=0., block_size=2048):
        if any(not isinstance(v, int) or v < 1 for v in (top_k, min_support, block_size)):
            raise ValueError("Neighbour count, support and block size must be positive integers")
        if shrinkage < 0 or not np.isfinite(shrinkage):
            raise ValueError("Expected finite nonnegative shrinkage")
        self.top_k = top_k
        self.min_support = min_support
        self.shrinkage = shrinkage
        self.block_size = block_size

    def fit(self, train, catalogue, products):
        super().fit(train, catalogue, products)
        # Phase 1C assigns consecutive sorted IDs. Reject any incompatible mapping.
        for field, idx, mapping in [("user_id", "user_idx", self.users),
                                    ("parent_asin", "item_idx", self.index)]:
            if idx in train and not train[field].map(mapping).eq(train[idx]).all():
                raise ValueError(f"Inconsistent training mapping: {idx}")
        if "catalogue_idx" in catalogue and not catalogue.parent_asin.map(
                self.index).eq(catalogue.catalogue_idx).all():
            raise ValueError("Inconsistent catalogue mapping")
        # Parent class stores the highest rating per pair, including low ratings.
        self.positive = (self.history >= 4).astype(np.int32)
        self.similarity, self.support_histogram = neighbours(
            self.positive, self.top_k, self.min_support, self.shrinkage, self.block_size)
        return self

    def _rank(self, seeds, excluded, k):
        scores = defaultdict(float)
        for seed in seeds:
            a, b = self.similarity.indptr[seed:seed + 2]
            for j in range(a, b):
                item = self.similarity.indices[j]
                if item not in excluded:
                    scores[item] += self.similarity.data[j]
        best = sorted(scores, key=lambda i: (-scores[i], i))[:max(k, 0)]
        return [dict(self._result(i, scores[i]), source="item_cf") for i in best]

    def recommend(self, user_id, k=10):
        seen, ratings = self._history(user_id)
        excluded = set(seen)
        results = self._rank([i for i, r in zip(seen, ratings) if r >= 4], excluded, k)
        excluded.update(self.index[r["parent_asin"]] for r in results)
        if len(results) < k:
            results.extend(dict(r, source="popularity")
                           for r in self._popular(excluded, k - len(results)))
        return results

    def similar_products(self, product_id, k=10):
        return self._rank([self.index[product_id]], set(), k)
