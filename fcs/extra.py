"""Additions made after the presentation (December 2026). Nothing in the original files changes.

  - TrajectoryTracker, train_proxy: a proxy run that keeps every example's loss in every epoch
  - pool_embed: embeddings from two layers plus logits
  - similarity_x: cosine or Euclidean (CRAIG-style) similarity
  - select_x: the original selection methods with a choice of similarity, plus three baselines
    from the literature (Moderate coreset, CCS, D2 Pruning)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import iterate_batches, normalize
from .select import Method, class_budgets, direction_score, greedy_fl, select_subset
from .train import ForgettingTracker, TrainConfig, _build, _lr_at, _sgd_step, evaluate
from .utils import sync


# ------------------------------------------------------------------ proxy with trajectories

class TrajectoryTracker(ForgettingTracker):
    """ForgettingTracker that also keeps, for every epoch, each example's training loss and whether
    it was classified correctly at its presentation in that epoch (the training forward pass, with
    augmentation). An example that a shuffled epoch drops (the last incomplete batch) stays NaN /
    255 for that epoch."""

    def __init__(self, n: int, device: torch.device, epochs: int, snapshot_epochs: tuple = (10,)):
        super().__init__(n, device, snapshot_epochs)
        self.epoch = 0
        self.loss_traj = torch.full((epochs, n), float("nan"), dtype=torch.float32, device=device)
        self.correct_traj = torch.full((epochs, n), 255, dtype=torch.uint8, device=device)

    @torch.no_grad()
    def update(self, pos, logits, y, losses):
        super().update(pos, logits, y, losses)
        self.loss_traj[self.epoch, pos] = losses.float()
        self.correct_traj[self.epoch, pos] = (logits.argmax(1) == y).to(torch.uint8)

    def end_epoch(self, epoch: int):
        super().end_epoch(epoch)
        self.epoch = min(self.epoch + 1, self.loss_traj.shape[0] - 1)


def features_all(model, x):
    """Pooled outputs of the last two stages of fcs.model.ResNet18: (layer3 [4w], layer4 [8w])."""
    out = F.relu(model.bn1(model.conv1(x)))
    h3 = model.layer3(model.layer2(model.layer1(out)))
    h4 = model.layer4(h3)
    return (torch.flatten(F.adaptive_avg_pool2d(h3, 1), 1), torch.flatten(F.adaptive_avg_pool2d(h4, 1), 1))


@torch.no_grad()
def pool_embed(model, x: torch.Tensor, bs: int = 1000) -> dict:
    """One float32 forward pass over x without augmentation, in eval mode. Returns numpy arrays:
    feat_l3 [n, 4w], feat_l4 [n, 8w] (penultimate layer), logits [n, C]."""
    was_training = model.training
    model.eval()
    l3, l4, lg = [], [], []
    for i in range(0, len(x), bs):
        xb = normalize(x[i:i + bs]).contiguous(memory_format=torch.channels_last)
        h3, h4 = features_all(model, xb)
        z = model.linear(h4)
        l3.append(h3.float().cpu())
        l4.append(h4.float().cpu())
        lg.append(z.float().cpu())
    model.train(was_training)
    return {"feat_l3": torch.cat(l3).numpy(), "feat_l4": torch.cat(l4).numpy(),
            "logits": torch.cat(lg).numpy()}


def train_proxy(x, y, cfg: TrainConfig, device, tracker, eval_sets=None, epoch_hook=None, verbose=True):
    """The loop of fcs.train.train_model with one addition: epoch_hook(epoch, model) after every
    epoch. Returns (model, info)."""
    amp = cfg.amp and device.type == "cuda"
    model, opt, scaler = _build(cfg, device, amp)
    n = len(x)
    steps_per_epoch = max(1, n // cfg.batch_size) if n >= cfg.batch_size else 1
    total = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_epochs * steps_per_epoch)
    sync(device)
    t0 = time.time()
    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_acc, cnt = 0.0, 0
        for pos in iterate_batches(n, cfg.batch_size, device):
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, warmup, cfg.lr)
            logits, losses, loss = _sgd_step(model, opt, scaler, amp, x[pos], y[pos])
            tracker.update(pos, logits, y[pos], losses)
            loss_acc += loss * len(pos)
            cnt += len(pos)
            step += 1
        tracker.end_epoch(epoch)
        if epoch_hook is not None:
            epoch_hook(epoch, model)
        if verbose and (epoch % cfg.log_every == 0 or epoch == cfg.epochs or epoch == 1):
            print(f"  epoch {epoch:4d}/{cfg.epochs}  loss {loss_acc / max(cnt, 1):.4f}  "
                  f"{time.time() - t0:7.1f}s", flush=True)
    sync(device)
    info = {"train_time_s": time.time() - t0}
    for name, (xe, ye) in (eval_sets or {}).items():
        info[f"{name}_acc"] = evaluate(model, xe, ye, amp)
    return model, info


# ------------------------------------------------------------------ similarity

def similarity_x(features: torch.Tensor, cols=None, metric: str = "cos") -> torch.Tensor:
    """Similarities in [0, 1], as facility location needs.

    cos: (1 + cosine) / 2, the similarity used everywhere in the original experiments.
    l2:  1 - d / d_max, with d the Euclidean distance and d_max the largest distance in the
         matrix: the similarity CRAIG uses for gradient embeddings (a constant minus the
         distance), rescaled to [0, 1].
    """
    f = features.float()
    if metric == "l2":
        d = torch.cdist(f, f if cols is None else f[cols])
        return d.div_(d.max().clamp(min=1e-12)).neg_().add_(1)
    z = F.normalize(f, dim=1)
    zc = z if cols is None else z[cols]
    return (z @ zc.T).add_(1).mul_(0.5)


# ------------------------------------------------------------------ baselines from the literature

@dataclass(frozen=True)
class XMethod:
    """A selection method outside the original set: moderate | ccs | d2 | d2c."""
    name: str
    beta: float = 0.0    # ccs, d2c: fraction of the hardest examples removed before selection
    knn: int = 2         # d2: neighbours per node
    gamma: float = 0.0   # d2: gamma_r of the reverse message passing
    direction: str = ""
    lam: float = 0.0
    m: float = 0.5
    keep: float = 0.4

    @property
    def key(self) -> str:
        if self.name == "ccs":
            return f"ccs_beta{self.beta:g}"
        if self.name == "d2":
            return f"d2_k{self.knn}_g{self.gamma:g}"
        if self.name == "d2c":
            return f"d2c_b{self.beta:g}_k{self.knn}_g{self.gamma:g}"
        return self.name

    @property
    def deterministic(self) -> bool:
        return self.name != "ccs"


def ccs_select(k_total: int, raw: np.ndarray, rank: np.ndarray, beta: float, rng,
               n_strata: int = 50) -> np.ndarray:
    """Coverage-centric Coreset Selection (Zheng et al., ICLR 2023, Algorithm 1), on the whole pool.

    1. Remove the floor(beta * n) hardest examples (largest raw score; ties broken by rank).
    2. Split the remaining range of the raw score into n_strata intervals of equal width.
    3. Go through the non-empty strata from the smallest to the largest; each gets
       min(its size, remaining budget // strata left) examples, drawn uniformly at random.
    """
    n = len(raw)
    order = np.lexsort((rank, raw))                  # ascending difficulty
    kept = order[: n - int(np.floor(beta * n))]
    v = raw[kept].astype(np.float64)
    lo, hi = v.min(), v.max()
    if hi <= lo:
        b = np.zeros(len(kept), dtype=np.int64)
    else:
        b = np.minimum((n_strata * (v - lo) / (hi - lo)).astype(np.int64), n_strata - 1)
    strata = sorted([kept[b == i] for i in range(n_strata) if (b == i).any()], key=len)
    budget, out = min(k_total, len(kept)), []
    for i, st in enumerate(strata):
        take = min(len(st), budget // (len(strata) - i))
        out.append(rng.choice(st, size=take, replace=False))
        budget -= take
    return np.sort(np.concatenate(out))


def d2_select(k_total: int, raw: np.ndarray, features: np.ndarray, device, knn: int,
              gamma_r: float, gamma_f: float = 1.0, chunk: int = 2048) -> np.ndarray:
    """D2 Pruning (Maharana et al., ICLR 2024), on the whole pool.

    Graph: undirected; i and j are linked if either is among the other's knn nearest neighbours
    (Euclidean distance d between L2-normalised embeddings). Forward message passing, one round:
        x_i <- x_i + sum_{j in N(i)} exp(-gamma_f * d_ij^2) * x_j       with x = difficulty score.
    Selection with reverse message passing: repeatedly take the example with the largest x, then
        x_j <- x_j - exp(-gamma_r * d_kj^2) * x_k   for the neighbours j of the selected k.
    """
    from scipy import sparse

    z = F.normalize(torch.from_numpy(features).to(device).float(), dim=1)
    n = len(z)
    rows, cols, vals = [], [], []
    for i in range(0, n, chunk):
        sim = z[i:i + chunk] @ z.T
        r = torch.arange(sim.shape[0], device=sim.device)
        sim[r, r + i] = -2.0                                    # a node is not its own neighbour
        top = sim.topk(knn, dim=1)
        rows.append(np.repeat(np.arange(i, i + sim.shape[0]), knn))
        cols.append(top.indices.cpu().numpy().ravel())
        vals.append((2 - 2 * top.values).clamp(min=1e-12).cpu().numpy().ravel())  # squared distance
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    vals = np.concatenate(vals).astype(np.float64)
    g = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    g = g.maximum(g.T).tocsr()                                  # undirected, d^2 on the edges
    x = raw.astype(np.float64).copy()
    wf = g.copy()
    wf.data = np.exp(-gamma_f * wf.data)
    x = x + wf @ x
    wr = g.copy()
    wr.data = np.exp(-gamma_r * wr.data)
    indptr, indices, data = wr.indptr, wr.indices, wr.data
    chosen = np.zeros(n, dtype=bool)
    out = []
    for _ in range(min(k_total, n)):
        e = int(np.argmax(np.where(chosen, -np.inf, x)))
        chosen[e] = True
        out.append(e)
        sl = slice(indptr[e], indptr[e + 1])
        x[indices[sl]] -= data[sl] * x[e]
    return np.sort(np.array(out))


def select_x(method, budget: float, labels: np.ndarray, rank: np.ndarray, features: np.ndarray,
             device, seed: int = 0, metric: str = "cos", raw: np.ndarray | None = None) -> np.ndarray:
    """Sorted pool positions of the selected subset.

    method: a fcs.select.Method (random, fl, topk, combined, prefilter) or an XMethod.
    metric: similarity of the coverage term. With "cos" the original code path is used unchanged.
    raw:    un-ranked difficulty scores (forgetting counts); needed by ccs and d2 only.
    """
    budgets = class_budgets(labels, budget)
    if isinstance(method, XMethod):
        k_total = sum(budgets.values())
        if method.name == "ccs":
            return ccs_select(k_total, raw, rank, method.beta, np.random.default_rng(seed))
        if method.name == "d2":
            return d2_select(k_total, raw, features, device, method.knn, method.gamma)
        if method.name == "d2c":
            # D2 Pruning as the released code runs it for small coresets (--coreset-mode class,
            # --label-balanced, --mis-ratio beta): inside each class, drop the fraction beta of the
            # hardest examples, then graph-based selection of the class budget among the rest.
            out = []
            for c, k in budgets.items():
                idx = np.flatnonzero(labels == c)
                order = idx[np.lexsort((rank[idx], raw[idx]))]            # ascending difficulty
                kept = np.sort(order[: len(idx) - int(np.floor(method.beta * len(idx)))])
                out.append(kept[d2_select(k, raw[kept], features[kept], device, method.knn, method.gamma)])
            return np.sort(np.concatenate(out))
        if method.name == "moderate":
            # Moderate coreset (Xia et al., ICLR 2023): score = Euclidean distance of the feature
            # to its class centre; keep the examples whose score is closest to the class median.
            out = []
            for c, k in budgets.items():
                idx = np.flatnonzero(labels == c)
                f = features[idx].astype(np.float64)
                dist = np.linalg.norm(f - f.mean(0), axis=1)
                out.append(idx[np.argsort(np.abs(dist - np.median(dist)), kind="stable")[:k]])
            return np.sort(np.concatenate(out))
        raise ValueError(f"unknown method {method.name}")
    if metric == "cos" or method.name in ("random", "topk", "full"):
        return select_subset(method, budget, labels, rank, features, device, seed=seed)
    out = []
    for c, k in budgets.items():                    # fl / combined / prefilter with another metric
        idx = np.flatnonzero(labels == c)
        s = direction_score(rank[idx], method.direction, method.m)
        feats = torch.from_numpy(features[idx]).to(device)
        st = torch.from_numpy(s.astype(np.float32)).to(device)
        cols = None
        if method.name == "prefilter":
            keep = max(k, int(round(method.keep * len(idx))))
            cols = torch.from_numpy(np.sort(np.argsort(-s, kind="stable")[:keep])).to(device)
        sim = similarity_x(feats, cols, metric)
        lam = method.lam if method.name == "combined" else 0.0
        out.append(idx[np.array(greedy_fl(sim, k, st, lam, cols, concave=method.shape == "sqrt"))])
        del sim
    return np.sort(np.concatenate(out))
