import math

import pandas as pd
import pytest

from src.evaluation.freeze import variants
from src.evaluation.metrics import accuracy, band, eligibility


def test_accuracy_short_lists_multiple_hits_and_empty():
    result = accuracy(["x", "b", "a"], {"a", "b"}, 5)
    assert result == pytest.approx((.4, 1, (1/math.log2(3)+.5)/(1+1/math.log2(3)), 1, .5))
    assert accuracy(["x", "a"], {"a"}, 1) == (0,)*5
    assert accuracy([], {"a"}, 5) == (0,)*5
    with pytest.raises(ValueError):
        accuracy(["a", "a"], {"a"}, 5)


def test_segments():
    assert band(False, 0) == "cold"
    assert [band(True, i) for i in [0, 1, 4, 5, 19, 20]] == [
        "known_zero", "1-4", "1-4", "5-19", "5-19", "20+"]


def test_distinct_target_accounting():
    frame = pd.DataFrame(dict(user_id=list("uuvwx"), parent_asin=list("aabcd"),
        is_positive=[1,1,1,1,0], is_target=[True,False,False,False,False],
        eligible=[True,True,False,True,True], cold_item=[False,False,True,False,False],
        seen_in_train=[False,False,False,True,False]))
    info = eligibility(frame)
    for field in ("users", "targets", "duplicate_positive_events", "seen_pairs",
                  "outside_pairs", "excluded_no_positive"):
        assert info[field] == 1
    assert info["excluded_positive_users"] == 2


def test_ablations_preserve_ratios():
    weights = dict(popularity=.125, content=.25, item_cf=.5, bpr=.125)
    configs = variants(dict(pool=10, method="rrf", weights=weights))
    for source in weights:
        reduced = configs["without_" + source]["weights"]
        assert reduced[source] == 0
        assert sum(reduced.values()) == pytest.approx(1)
        assert all(w == pytest.approx(weights[s]/(1-weights[source]))
                   for s, w in reduced.items() if s != source)
