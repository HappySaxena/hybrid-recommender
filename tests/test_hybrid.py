import pandas as pd
import pytest

from src.models import Popularity, Content, ItemCF, BPR, BPRConfig
from src.recommender import Hybrid
from src.recommender.fusion import SOURCES, fuse
from src.recommender.experiment import diversity

EQUAL = dict.fromkeys(SOURCES, .25)


def row(pid, value, **extra):
    return dict(parent_asin=pid, score=value, **extra)


def test_merge_missing_fallback_constant_and_negative_scores():
    lists = dict(content=[row("x", 2), row("x", 2), row("y", 2)],
                 bpr=[row("x", -1), row("y", -3), row("z", None)],
                 item_cf=[row("a", 9, source="popularity")])
    x, y = fuse(lists, EQUAL, "minmax", 2)
    assert x["scores"] == {"content": 2, "bpr": -1}
    assert x["score"] == 1 and y["score"] == .5
    assert len(y["explanations"]) == 1
    assert fuse({}, EQUAL, "rrf", 10) == []


def test_rrf_and_ties():
    lists = dict(content=[row("b", 2), row("a", 2)])
    assert fuse(lists, EQUAL, "minmax", 2)[0]["parent_asin"] == "a"
    assert fuse(lists, EQUAL, "rrf", 2, 1)[0]["score"] == pytest.approx(1 / 61)
    for value in (-1, .5, float("nan")):
        with pytest.raises(ValueError):
            fuse(lists, dict(EQUAL, content=value), "rrf", 2)


@pytest.fixture(scope="module")
def engine():
    train = pd.DataFrame([("u","a",5), ("u","b",1), ("v","a",5), ("v","c",5),
                          ("w","d",2), ("z","e",5)], columns=["user_id","parent_asin","rating"])
    items = pd.DataFrame(dict(parent_asin=list("abcde"), description="", categories="",
                              title=["soap", "oil", "soap bar", "soap", "brush"]))
    models = [Popularity(), Content(), ItemCF(), BPR(BPRConfig(device="cpu", max_epochs=1))]
    return Hybrid(*(model.fit(train, items, items) for model in models))


def test_seeded_and_unseeded(engine):
    for user in (None, "w"):
        assert all(set(r["scores"]) == {"popularity"} for r in engine.recommend(user))
    assert engine.recommend(None, seeds=["unknown"]) == engine.recommend(None)
    results = {r["parent_asin"]: r["scores"] for r in engine.recommend(None, seeds=["a"])}
    assert set(results) == {"c", "d"}
    assert set(results["c"]) == {"content", "item_cf"}
    assert set(results["d"]) == {"content"}


def test_seen_and_inactive(engine):
    results = {r["parent_asin"]: r["scores"] for r in engine.recommend("u")}
    assert set(results) == {"c", "d", "e"}
    assert "bpr" not in results["d"] and "bpr" in results["c"]
    assert "c" not in [r["parent_asin"] for r in engine.recommend("u", seeds=["c"])]
    assert diversity(("a", "d", "e"), engine.models["content"]) == pytest.approx(2/3)


def test_custom_weights_with_no_active_bpr(engine):
    weights = dict.fromkeys(SOURCES, 0.)
    weights["bpr"] = 1.
    custom = Hybrid(*engine.models.values(), weights=weights)
    assert custom.recommend(None) == engine.recommend(None)
    assert custom.recommend(None, seeds=["a"]) == engine.recommend(None, seeds=["a"])


def test_explanations_for_low_and_zero_scores():
    lists = {"bpr": [row("a", -1), row("b", -2)]}
    first, last = fuse(lists, EQUAL, "minmax", 2)
    assert "top collaborative predictions" in first["explanations"][0]
    assert last["score"] == 0
    assert "zero scores" in last["explanations"][0]
    fallback = fuse({"popularity": [row("c", 0)]}, EQUAL, "rrf", 1)
    assert "no recorded likes" in fallback[0]["explanations"][0]
