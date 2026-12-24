import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from src.models.bpr import BPR, Config, Triplets, bpr_loss


def test_sampling_skips_observed_and_full_users():
    history = csr_matrix([[5, 1, 3, 0], [4, 4, 4, 4], [0, 5, 0, 0], [1, 0, 0, 0]])
    sampler = Triplets(history)
    rng = np.random.default_rng(1)
    draws = np.vstack([sampler.draw(rng) for _ in range(50)])
    assert set(map(tuple, draws)) == {(0, 0, 3), (2, 1, 0), (2, 1, 2), (2, 1, 3)}


def test_loss_sign_stability_and_regularization():
    one = torch.ones(1, 1)
    assert bpr_loss(one, one, one, .1).item() == pytest.approx(math.log(2) + .3)
    assert bpr_loss(one, one, -one, 0).item() == pytest.approx(math.log1p(math.exp(-2)))
    assert bpr_loss(one, -1000*one, one, 0).item() == pytest.approx(1001)


def test_sampling_random_sparse_rows():
    rng = np.random.default_rng(17)
    data = rng.integers(0, 6, size=(150, 19))
    data[0] = 0
    data[1] = 5
    sampler = Triplets(csr_matrix(data))
    draws = sampler.draw(rng)
    assert len(draws) == (data[(data == 0).any(axis=1)] >= 4).sum()
    u, p, j = draws.T
    assert (data[u, p] >= 4).all() and (data[u, j] == 0).all()
    assert not np.array_equal(draws, sampler.draw(rng))


def test_no_trainable_pairs():
    train = pd.DataFrame(dict(user_id=["u"], parent_asin=["a"], rating=[5]))
    items = pd.DataFrame(dict(parent_asin=["a"], title=["A"]))
    model = BPR(Config(device="cpu")).fit(train, items, items)
    assert not model.active_items.any()
    assert model.recommend("u") == []
    assert model.recommend(None)[0]["source"] == "popularity"


def test_checkpoint_seen_and_untrained_items(tmp_path):
    train = pd.DataFrame([("u","a",5), ("u","a",4), ("u","b",1), ("v","c",4),
                          ("w","d",2), ("v","b",5)],
                         columns=["user_id", "parent_asin", "rating"])
    items = pd.DataFrame(dict(parent_asin=list("abcd"), title=list("ABCD")))
    val = pd.DataFrame(dict(user_id=["u"], parent_asin=["c"], is_target=[True]))
    cfg = Config(embedding_dim=4, max_epochs=4, patience=1, device="cpu")
    model = BPR(cfg).fit(train, items, items, val)
    assert len(Triplets(model.history).users) == 3
    assert model.best_epoch == 1 and len(model.curve) == 2
    assert [r["parent_asin"] for r in model.recommend("u")] == ["c"]
    assert model.recommend("new")[0]["source"] == "popularity"
    assert all(r["parent_asin"] != "d" for r in model.recommend("w"))
    path = tmp_path / "checkpoint"
    model.save(path)
    restored = BPR.load(path)
    users = ["u", "v", "new", "w"]
    assert list(restored.recommend_many(users)) == list(model.recommend_many(users))
    assert restored.config == cfg
    first = BPR(Config(embedding_dim=4, max_epochs=1, device="cpu")).fit(train, items, items)
    assert torch.equal(first.net.items.weight, restored.net.items.weight)

