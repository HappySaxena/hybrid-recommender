import math

import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from src.models import Content, Popularity
from src.models.evaluation import coverage, evaluate, ranking_metrics


@pytest.fixture
def inputs():
    train = pd.DataFrame([
        ("u", "a", 4), ("u", "a", 4), ("u", "b", 5), ("u", "e", 2),
        ("v", "b", 4), ("w", "c", 4), ("x", "d", 1), ("y", "f", 5),
    ], columns=["user_id", "parent_asin", "rating"])
    catalogue = pd.DataFrame({"parent_asin": list("fedcba")})
    meta = pd.DataFrame({"parent_asin": list("abcdez"),
                         "title": ["rose", "mint", "", "", "mint", "futureword"],
                         "description": ["", "", "rose", "", "", ""],
                         "categories": ["", "", "", "mint", "", ""]})
    return train, catalogue, meta


def ids(results):
    return [r["parent_asin"] for r in results]


def test_popularity(inputs):
    model = Popularity().fit(*inputs)
    assert ids(model.recommend("new", 4)) == list("bacf")
    assert model.recommend("new")[0]["score"] == 2
    assert ids(model.recommend("u")) == list("cfd")
    assert model.recommend("u", 0) == []


def test_content_weights_seeds_and_exclusions(inputs):
    model = Content().fit(*inputs)
    assert isspmatrix_csr(model.features)
    assert "futureword" not in model.vectorizer.vocabulary_
    result = model.recommend("u", 2)
    assert ids(result) == ["d", "c"]
    assert result[0]["score"] == pytest.approx(2 / math.sqrt(5))
    assert ids(model.similar_products("b")) == ["d", "e"]
    assert ids(model.recommend_from_seeds(["a", "z"], 1)) == ["c"]
    assert model.similar_products("f") == []
    with pytest.raises(KeyError):
        model.similar_products("z")


@pytest.mark.parametrize("cls", [Popularity, Content])
def test_roundtrip_and_determinism(inputs, tmp_path, cls):
    model = cls().fit(*inputs)
    path = tmp_path / "model.joblib"
    model.save(path)
    reloaded = cls.load(path)
    shuffled = cls().fit(*(d.iloc[::-1] for d in inputs))
    for user in ["new", "u", "y"]:
        assert model.recommend(user) == reloaded.recommend(user) == shuffled.recommend(user)


def test_empty_profile_fallback(inputs):
    pop = Popularity().fit(*inputs)
    model = Content().fit(*inputs)
    for user in ["new", "x", "y"]:
        assert model.recommend(user) == pop.recommend(user)
    train, catalogue, meta = inputs
    model.fit(train, catalogue, meta.iloc[:0])
    assert model.recommend("u") == pop.recommend("u")


def test_metrics_and_slices(inputs):
    assert ranking_metrics(["a", "b"], {"b"}, 2) == pytest.approx((.5, 1, 1/math.log2(3)))
    assert coverage(["a", "a", "b"], list("abcd")) == .5
    validation = pd.DataFrame(dict(user_id=["u", "new", "other"],
                                   parent_asin=["c", "b", "z"], is_target=[True, True, False]))
    report = evaluate(Popularity().fit(*inputs), validation, 1).set_index("segment")
    assert report.loc["all", "users"] == 2
    assert report.loc["all", "coverage"] == pytest.approx(2/6)
    assert report.recall.eq(1).all()
