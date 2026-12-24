import math

import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from src.models import ItemCF


@pytest.fixture
def inputs():
    # a and b have two common reviewers. c shares one with each.
    train = pd.DataFrame([
        ("u", "a", 4), ("u", "a", 5), ("u", "b", 4), ("u", "d", 2),
        ("v", "a", 5), ("v", "b", 4), ("v", "c", 5),
        ("w", "a", 4), ("w", "d", 5), ("x", "e", 5), ("y", "c", 1),
    ], columns=["user_id", "parent_asin", "rating"])
    items = pd.DataFrame({"parent_asin": list("abcde"), "title": list("ABCDE")})
    return train, items, items


def test_binary_cosine_and_blocks(inputs):
    model = ItemCF(block_size=1).fit(*inputs)
    assert isspmatrix_csr(model.positive) and model.positive.nnz == 8
    assert set(model.positive.data) == {1}
    assert model.support_histogram == {1: 3, 2: 1}
    assert model.similarity[0, 1] == pytest.approx(2 / math.sqrt(6))
    assert not model.similarity.diagonal().any()
    other = ItemCF(block_size=4).fit(*inputs)
    assert (model.similarity != other.similarity).nnz == 0


def test_threshold_shrinkage_and_ties(inputs):
    model = ItemCF(min_support=2, shrinkage=2).fit(*inputs)
    assert model.similarity.nnz == 2
    assert model.similarity[0, 1] == pytest.approx(1 / math.sqrt(6))
    capped = ItemCF(top_k=2).fit(*inputs)
    assert [r["parent_asin"] for r in capped.similar_products("a")] == ["b", "c"]


def test_seen_aggregation_and_backfill(inputs, tmp_path):
    model = ItemCF().fit(*inputs)
    rows = model.recommend("u")
    assert [r["parent_asin"] for r in rows] == ["c", "e"]
    assert rows[0]["score"] == pytest.approx(1/math.sqrt(3) + 1/math.sqrt(2))
    assert [r["source"] for r in rows] == ["item_cf", "popularity"]
    model.save(tmp_path / "cf")
    assert ItemCF.load(tmp_path / "cf").recommend("u") == rows


def test_isolation_and_unknowns(inputs):
    model = ItemCF().fit(*inputs)
    assert model.similar_products("e") == []
    with pytest.raises(KeyError):
        model.similar_products("unknown")
    for user in ["new", "x", "y"]:
        assert all(r["source"] == "popularity" for r in model.recommend(user))
    assert model.recommend("new", 1)[0]["parent_asin"] == "a"
    assert model.recommend("u", 0) == []
    assert ItemCF(min_support=99).fit(*inputs).similarity.nnz == 0


def test_reject_wrong_mapping(inputs):
    train, catalogue, products = inputs
    with pytest.raises(ValueError, match="item_idx"):
        ItemCF().fit(train.assign(item_idx=0), catalogue, products)
