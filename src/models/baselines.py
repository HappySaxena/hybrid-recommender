"""Static training-only history, with catalogue rows ordered by parent ID."""
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Popularity:
    def fit(self, train, catalogue, products):
        ids = sorted(catalogue.parent_asin.unique())
        if not ids or not set(ids).issubset(train.parent_asin.unique()):
            raise ValueError("Catalogue must contain only training products")
        self.ids = ids
        self.index = dict(zip(ids, range(len(ids))))
        meta = products.set_index("parent_asin").reindex(ids)
        self.titles = meta.title.fillna("").tolist()

        pairs = (train[train.parent_asin.isin(ids)]
                 .groupby(["user_id", "parent_asin"], as_index=False).rating.max())
        rows, users = pd.factorize(pairs.user_id)
        self.users = dict(zip(users, range(len(users))))
        cols = pairs.parent_asin.map(self.index).to_numpy()
        ratings = pairs.rating.to_numpy(dtype=np.float32)
        self.history = csr_matrix((ratings, (rows, cols)), shape=(len(users), len(ids)))
        self.counts = np.bincount(cols[ratings >= 4], minlength=len(ids))
        self.order = np.argsort(-self.counts, kind="stable").tolist()
        return self

    def _history(self, user_id):
        row = self.users.get(user_id)
        if row is None:
            return [], []
        start, end = self.history.indptr[row:row + 2]
        return self.history.indices[start:end], self.history.data[start:end]

    def _result(self, i, score):
        return dict(parent_asin=self.ids[i], score=float(score), title=self.titles[i])

    def _popular(self, excluded, k):
        results = []
        for i in self.order:
            if len(results) >= k:
                break
            if i not in excluded:
                results.append(self._result(i, self.counts[i]))
        return results

    def recommend(self, user_id, k=10):
        seen, _ = self._history(user_id)
        return self._popular(set(seen), k)

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        """Only load trusted local artifacts."""
        model = joblib.load(path)
        if type(model) is not cls:
            raise TypeError("Unexpected model type")
        return model


class Content(Popularity):
    def fit(self, train, catalogue, products):
        super().fit(train, catalogue, products)
        meta = products.set_index("parent_asin").reindex(self.ids)
        fields = meta[["title", "description", "categories"]].fillna("")
        documents = fields.title + " " + fields.description + " " + fields.categories
        self.vectorizer = TfidfVectorizer(dtype=np.float32, stop_words="english")
        try:
            self.features = self.vectorizer.fit_transform(documents).tocsr()
        except ValueError as error:
            if "empty vocabulary" not in str(error):
                raise
            self.vectorizer = None
            self.features = csr_matrix((len(self.ids), 0), dtype=np.float32)
        self.postings = self.features.T.tocsr()
        return self

    def _rank(self, weights, excluded, k):
        if k <= 0:
            return []
        if not weights:
            return self._popular(excluded, k)
        # One sparse weighted row times the item-term matrix.
        indices = sorted(weights)
        row = csr_matrix(([weights[i] for i in indices], indices, [0, len(indices)]),
                         shape=(1, len(self.ids)), dtype=np.float32)
        profile = row @ self.features
        if not profile.nnz:
            return self._popular(excluded, k)
        scores = normalize(profile) @ self.postings
        order = np.lexsort((scores.indices, -scores.data))
        results = []
        for j in order:
            i = scores.indices[j]
            if i not in excluded:
                results.append(self._result(i, scores.data[j]))
                if len(results) == k:
                    break
        # Unmatched items have cosine zero, tied by ascending parent ID.
        if len(results) < k:
            blocked = excluded.union(scores.indices)
            for i in range(len(self.ids)):
                if i not in blocked:
                    results.append(self._result(i, 0))
                    if len(results) == k:
                        break
        return results

    def recommend(self, user_id, k=10):
        seen, ratings = self._history(user_id)
        weights = {i: r - 3 for i, r in zip(seen, ratings) if r >= 4}
        return self._rank(weights, set(seen), k)

    def recommend_from_seeds(self, product_ids, k=10):
        weights = {self.index[p]: 1 for p in product_ids if p in self.index}
        return self._rank(weights, set(weights), k)

    def similar_products(self, product_id, k=10):
        if product_id not in self.index:
            raise KeyError(product_id)
        i = self.index[product_id]
        if not self.features[i].nnz:
            return []
        return [r for r in self._rank({i: 1}, {i}, k) if r["score"] > 0]
