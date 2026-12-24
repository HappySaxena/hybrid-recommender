"""Training and early stopping. Validation never enters the sampler."""
from time import perf_counter

import numpy as np
import torch

from .bpr import Factors
from .evaluation import evaluate


def optimize(model, samples, validation):
    cfg = model.config
    if min(cfg.max_epochs, cfg.batch_size, cfg.patience, cfg.embedding_dim) < 1 or cfg.l2 < 0:
        raise ValueError("Invalid training configuration")
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model.net = Factors(model.history.shape, cfg.embedding_dim).to(device)
    optimizer = torch.optim.SparseAdam(model.net.parameters(), lr=cfg.learning_rate)
    model.curve = []
    model.best_epoch = 0
    if not len(samples.users):
        model.net.cpu().eval()
        return
    warm = None
    if validation is not None:
        warm = validation[validation.is_target & validation.user_id.isin(model.users)]
        if warm.empty:
            raise ValueError("Early stopping requires warm validation targets")
    best = -np.inf
    for epoch in range(1, cfg.max_epochs + 1):
        start = perf_counter()
        model.net.train()
        triples = torch.as_tensor(samples.draw(rng), device=device)
        total = torch.zeros((), device=device)
        for batch in triples.split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.net(batch, cfg.l2)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        record = dict(epoch=epoch, loss=total.item()/len(triples),
                      train_seconds=perf_counter()-start)
        model.net.eval()
        score = epoch
        if warm is not None:
            metrics = evaluate(model, warm).iloc[0]
            for key in ("precision", "recall", "ndcg", "coverage"):
                record[key] = float(metrics[key])
            score = record["ndcg"]
        model.curve.append(record)
        print(cfg.embedding_dim, record, flush=True)
        if score > best:
            best = score
            model.best_epoch = epoch
            state = {k: v.detach().to("cpu", copy=True) for k, v in model.net.state_dict().items()}
        elif epoch - model.best_epoch >= cfg.patience:
            break
    model.net.cpu().load_state_dict(state)
    model.net.eval()

