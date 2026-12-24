"""Compare BPR dimensions on the frozen Phase 1C validation protocol."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from .bpr import BPR, Config
from .evaluation import evaluate
from .experiment_cf import benchmark


def run(dimensions=(64, 32, 128), config=Config(), data=Path("data/processed"),
        out=Path("artifacts")):
    out.mkdir(exist_ok=True, parents=True)
    train, catalogue, products, validation = [
        pd.read_parquet(data / f"{name}.parquet")
        for name in ("train", "catalogue", "products", "validation")]
    if train.timestamp.max() >= validation.timestamp.min():
        raise ValueError("Overlapping training and validation windows")
    best = -1
    path = out / "bpr.joblib"
    curves, reports = [], []
    for dim in dimensions:
        start = perf_counter()
        model = BPR(replace(config, embedding_dim=dim)).fit(train, catalogue, products, validation)
        elapsed = perf_counter() - start
        curve = pd.DataFrame(model.curve).assign(dim=dim)
        curves.append(curve)
        report = evaluate(model, validation).assign(
            dim=dim, best_epoch=model.best_epoch, fit_seconds=elapsed,
            training_seconds=curve.train_seconds.sum())
        reports.append(report)
        score = report.loc[report.segment.eq("warm"), "ndcg"].item()
        if score > best:
            best = score
            model.save(path)
        pd.concat(curves).to_csv(out / "bpr_epochs.csv", index=False)
        pd.concat(reports).to_csv(out / "bpr_validation.csv", index=False)
        print(report.to_string(index=False), flush=True)
        del model
    selected = BPR.load(path)
    summary = dict(config=asdict(selected.config), best_epoch=selected.best_epoch,
                   torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                   parameters=sum(p.numel() for p in selected.net.parameters()),
                   active_users=int(selected.active_users.sum()),
                   active_items=int(selected.active_items.sum()),
                   bytes=path.stat().st_size, **benchmark(selected, validation))
    (out / "bpr_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", nargs="+", type=int, default=[64, 32, 128])
    for key, value in asdict(Config()).items():
        if key != "embedding_dim":
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = vars(parser.parse_args())
    torch.set_num_threads(2)
    run(args.pop("dimensions"), Config(**args))

