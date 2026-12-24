import pandas as pd
import pytest

from src.preprocessing.clean import clean_products, clean_reviews
from src.preprocessing.split import mapping, prepare, temporal_split


def review(user="u", item="p", time=1, rating=4, **extra):
    return dict(user_id=user, parent_asin=item, timestamp=time, rating=rating, **extra)


def test_full_record_duplicates_and_validation():
    rows = [review(), review(), review(asin="variant"), review(time=2, rating=3.5),
            review(user=None), review(item=" "), review(time="bad"), review(rating=6)]
    data, stats = clean_reviews(rows)
    assert stats["exact_duplicates"] == 1 and stats["invalid_rows"] == 4
    assert data.rating.tolist() == [4, 4, 3.5]
    assert data.is_positive.tolist() == [1, 1, 0]
    assert str(data.timestamp.dt.tz) == "UTC"
    with pytest.raises(ValueError, match="rating"):
        clean_reviews([{"user_id": "x"}])


def test_global_ties():
    data, _ = clean_reviews([review(str(i), time=t) for i, t in
                             enumerate([1]*7 + [2]*2 + [3])])
    train, val, test = temporal_split(data.iloc[::-1]).values()
    assert [len(train), len(val), len(test)] == [7, 2, 1]
    assert train.timestamp.max() < val.timestamp.min() < test.timestamp.min()
    with pytest.raises(ValueError):
        temporal_split(train)


def test_frozen_history_and_unknowns():
    parts = {
        "train": clean_reviews([review("z", "b", rating=2), review("a", "a")])[0],
        "validation": clean_reviews([review("new", "x", 2), review("z", "a", 2)])[0],
        "test": clean_reviews([review("new", "x", 3), review("z", "b", 3),
                               review("z", "a", 3, 3), review("z", "a", 4),
                               review("z", "a", 5), review("new", "a", 6)])[0],
    }
    tables = prepare(parts)
    pd.testing.assert_frame_equal(tables["users"], mapping(parts["train"].user_id[::-1], "user_idx"))
    assert tables["catalogue"].parent_asin.tolist() == ["a", "b"]
    test = parts["test"]
    assert test.iloc[0][["user_idx", "item_idx", "catalogue_idx"]].tolist() == [-1]*3
    assert test.seen_in_train.tolist() == [False, True, False, False, False, False]
    assert test.is_target.tolist() == [False, False, False, True, False, True]
    assert test.iloc[-1].cold_user and not test.iloc[-1].cold_item


def test_metadata_allowlist_and_missing_product():
    products, _ = clean_products([dict(parent_asin=" a ", title=" A  &amp; B ",
                                       description=[" x "], categories=[],
                                       average_rating=5, rating_number=7)], ["a", "b"])
    assert set(products.columns) == {"parent_asin", "title", "description",
                                     "categories", "has_metadata"}
    assert products.set_index("parent_asin").loc["a", "title"] == "A & B"
    assert not products.set_index("parent_asin").loc["b", "has_metadata"]
