"""Fit baselines and evaluate validation targets only."""
from pathlib import Path

import pandas as pd

from . import Content, Popularity
from .evaluation import evaluate


def run(data=Path("data/processed"), out=Path("artifacts")):
    out.mkdir(exist_ok=True, parents=True)
    train, catalogue, products, validation = [
        pd.read_parquet(data / f"{name}.parquet")
        for name in ("train", "catalogue", "products", "validation")
    ]
    if train.timestamp.max() >= validation.timestamp.min():
        raise ValueError("Overlapping training and validation windows")
    reports = []
    for cls in (Popularity, Content):
        model = cls().fit(train, catalogue, products)
        path = out / f"{cls.__name__.lower()}.joblib"
        model.save(path)
        del model
        reports.append(evaluate(cls.load(path), validation))
    report = pd.concat(reports, ignore_index=True)
    report.to_csv(out / "validation.csv", index=False)
    print(report.to_string(index=False, float_format="{:.8f}".format))


if __name__ == "__main__":
    run()
