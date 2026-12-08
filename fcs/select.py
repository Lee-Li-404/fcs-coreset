"""Subset selection: difficulty ranks, facility location + lambda * score greedy, baselines.

All selection runs per class. Indices returned by `select_subset` are positions in the
selection pool (0..len(pool)-1), not indices into the raw CIFAR-10 training set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

PREFILTER_KEEP = 0.4
STOCH_EPS = 0.01  # stochastic greedy accuracy parameter: guarantee 1 - 1/e - eps


# ---------------------------------------------------------------- scores

def forgetting_rank(labels: np.ndarray, forgets: np.ndarray, never_learned: np.ndarray,
                    mean_loss: np.ndarray) -> np.ndarray:
    """Within-class percentile rank in [0, 1]; 1 = most often forgotten (hardest).

    Never-learned examples count as the most forgettable (Toneva et al.).
    Ties in forgetting count, which are common at 0, are broken by mean training loss.
    """
    counts = forgets.astype(np.float64).copy()
    counts[never_learned] = counts.max() + 1
    rank = np.zeros(len(labels), dtype=np.float64)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        order = np.lexsort((mean_loss[idx], counts[idx]))  # ascending: easiest first
        r = np.empty(len(idx))
        r[order] = np.arange(len(idx)) / max(1, len(idx) - 1)
        rank[idx] = r
    return rank


def value_rank(labels: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Within-class percentile rank in [0, 1] of any real-valued difficulty score (EL2N, current
    loss, ...); 1 = largest value = hardest. Ties keep their original order."""
    rank = np.zeros(len(labels), dtype=np.float64)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        order = np.argsort(values[idx], kind="stable")
        r = np.empty(len(idx))
        r[order] = np.arange(len(idx)) / max(1, len(idx) - 1)
        rank[idx] = r
    return rank


# ---------------------------------------------------------------- greedy

def similarity(features: torch.Tensor, cols: torch.Tensor | None = None) -> torch.Tensor:
    """(1 + cosine) / 2, so all similarities are in [0, 1] as facility location needs.

    Returns [n, n], or [n, len(cols)] when `cols` is given: only the candidate columns are ever
    computed, so the pre-filter needs about keep-fraction of the memory.
    """
    z = F.normalize(features.float(), dim=1)
    zc = z if cols is None else z[cols]
    return (z @ zc.T).add_(1).mul_(0.5)  # in place: no second n x n temporary


def greedy_fl(sim: torch.Tensor, k: int, scores: torch.Tensor | None = None, lam: float = 0.0,
              cols: torch.Tensor | None = None, concave: bool = False) -> list[int]:
    """Greedy maximization over one class of

        FL(S)/|V| + lam * mean_{j in S} s_j              (default: modular bonus)
        FL(S)/|V| + lam * sqrt( (1/k) sum_{j in S} s_j )   (concave=True)

    sim:    [n, m] similarities; rows = points to cover (all of V), columns = candidates.
    scores: [n] values in [0, 1] (the bonus of each example: rank, 1 - rank, or 1 - |rank - m|).
    cols:   [m] class positions of the candidate columns (pre-filter); default: all n.
    Coverage is always measured over all n rows. Returns class positions.

    With the modular bonus every example adds the same lam/k * s_j at every step, while coverage
    gains shrink as S grows, so coverage decides the early picks and the bonus the late ones. The
    concave version (a concave function of a modular one, still monotone submodular; used by
    CAL-SDS2, Das et al. 2023) makes the bonus gain shrink too, which keeps the two terms in step.
    """
    n, m = sim.shape
    if cols is None:
        cols = torch.arange(m, device=sim.device)
    k = min(k, m)
    s = bonus = None
    if scores is not None and lam != 0.0:
        s = scores.to(sim.device).float()[cols]
        bonus = (lam / k) * s
    total = 0.0  # sum of the scores selected so far (concave bonus only)
    cur = torch.zeros(n, device=sim.device)
    blocked = torch.zeros(m, dtype=torch.bool, device=sim.device)
    chosen = []
    for _ in range(k):
        gain = (sim - cur[:, None]).clamp_(min=0).sum(0) / n
        if bonus is not None:
            gain += lam * (((total + s) / k).sqrt() - (total / k) ** 0.5) if concave else bonus
        gain[blocked] = -float("inf")
        e = int(gain.argmax())
        chosen.append(int(cols[e]))
        blocked[e] = True
        if s is not None:
            total += float(s[e])
        cur = torch.maximum(cur, sim[:, e])
    return chosen


def stochastic_greedy_fl(features: torch.Tensor, k: int, scores: torch.Tensor | None = None,
                         lam: float = 0.0, cols: torch.Tensor | None = None, eps: float = STOCH_EPS,
                         gen: torch.Generator | None = None) -> list[int]:
    """Stochastic greedy (Mirzasoleiman et al. 2015) for the modular objective of `greedy_fl`.

    Each step draws (m/k)·ln(1/eps) of the remaining candidates at random and adds the best of
    them, so the (1 - 1/e - eps) guarantee holds in expectation. Similarity columns are computed on
    demand, so no [n, m] matrix is stored. features: [n, d] of the whole class; returns class positions.
    """
    z = F.normalize(features.float(), dim=1)
    n = z.shape[0]
    if cols is None:
        cols = torch.arange(n, device=z.device)
    m = len(cols)
    k = min(k, m)
    s = min(m, math.ceil(m / k * math.log(1 / eps)))
    bonus = None
    if scores is not None and lam != 0.0:
        bonus = (lam / k) * scores.to(z.device).float()
    remaining = cols.clone()
    cur = torch.zeros(n, device=z.device)
    chosen = []
    for _ in range(k):
        r = len(remaining)
        pick = torch.randperm(r, generator=gen)[:min(s, r)].to(z.device)
        sample = remaining[pick]
        block = (z @ z[sample].T).add_(1).mul_(0.5)
        gain = (block - cur[:, None]).clamp_(min=0).sum(0) / n
        if bonus is not None:
            gain += bonus[sample]
        e = int(gain.argmax())
        chosen.append(int(sample[e]))
        cur = torch.maximum(cur, block[:, e])
        keep = torch.ones(r, dtype=torch.bool, device=z.device)
        keep[pick[e]] = False
        remaining = remaining[keep]
    return chosen


def fl_value(sim: torch.Tensor, chosen) -> float:
    """Normalized facility-location value of a chosen set (for sanity checks)."""
    if len(chosen) == 0:
        return 0.0
    return sim[:, list(chosen)].max(1).values.mean().item()


# ---------------------------------------------------------------- methods

@dataclass(frozen=True)
class Method:
    name: str            # random | full | fl | topk | combined | prefilter
    direction: str = ""  # hard | easy | mid | "" (n/a)
    lam: float = 0.0
    keep: float = PREFILTER_KEEP  # pre-filter only: fraction of each class kept as candidates
    m: float = 0.5       # direction "mid" only: the target difficulty (rank) that is rewarded
    shape: str = "modular"  # combined only: "modular" (lam * mean bonus) or "sqrt" (concave bonus)
    solver: str = "dense"   # fl / combined / prefilter: "dense" (exact greedy) or "stochastic"

    @property
    def key(self) -> str:
        parts = [self.name]
        if self.direction == "mid":
            parts.append(f"mid{self.m:g}")
        elif self.direction:
            parts.append(self.direction)
        if self.name == "combined":
            parts.append(f"lam{self.lam:g}")
            if self.shape != "modular":
                parts.append(self.shape)
        if self.name == "prefilter" and self.keep != PREFILTER_KEEP:
            parts.append(f"keep{self.keep:g}")  # default 0.4 keeps the original run names
        if self.solver != "dense":
            parts.append(self.solver)
        return "_".join(parts)

    @property
    def deterministic(self) -> bool:
        return self.name != "random" and self.solver == "dense"


def direction_score(rank: np.ndarray, direction: str, m: float = 0.5) -> np.ndarray:
    """Per-example bonus in [0, 1]: hard -> rank, easy -> 1 - rank, mid -> 1 - |rank - m|.

    All three are non-negative, so FL + lam * (sum of bonuses) stays monotone submodular.
    """
    if direction == "easy":
        return 1.0 - rank
    if direction == "mid":
        return 1.0 - np.abs(rank - m)
    return rank


def class_budgets(labels: np.ndarray, budget: float) -> dict[int, int]:
    return {int(c): int(round(budget * (labels == c).sum())) for c in np.unique(labels)}


def select_subset(method: Method, budget: float, labels: np.ndarray, rank: np.ndarray,
                  features: np.ndarray, device: torch.device, seed: int = 0) -> np.ndarray:
    """Return sorted pool positions of the selected subset."""
    rng = np.random.default_rng(seed)
    out = []
    for c, k in class_budgets(labels, budget).items():
        idx = np.flatnonzero(labels == c)
        s = direction_score(rank[idx], method.direction, method.m)

        if method.name == "full":
            pick = np.arange(len(idx))
        elif method.name == "random":
            pick = rng.choice(len(idx), size=k, replace=False)
        elif method.name == "topk":
            pick = np.argsort(-s, kind="stable")[:k]
        elif method.name in ("fl", "combined", "prefilter"):
            feats = torch.from_numpy(features[idx]).to(device)
            st = torch.from_numpy(s.astype(np.float32)).to(device)
            cols = None
            if method.name == "prefilter":
                keep = max(k, int(round(method.keep * len(idx))))
                top = np.sort(np.argsort(-s, kind="stable")[:keep])
                cols = torch.from_numpy(top).to(device)
            lam = method.lam if method.name == "combined" else 0.0
            if method.solver == "stochastic":
                assert method.shape == "modular", "stochastic greedy supports the modular bonus only"
                gen = torch.Generator().manual_seed(int(seed) * 1000 + int(c))
                pick = np.array(stochastic_greedy_fl(feats, k, st, lam, cols, gen=gen))
            else:
                sim = similarity(feats, cols)
                pick = np.array(greedy_fl(sim, k, st, lam, cols, concave=method.shape == "sqrt"))
                del sim
        else:
            raise ValueError(f"unknown method {method.name}")
        out.append(idx[pick])
    return np.sort(np.concatenate(out))



def coverage_stats(pos: np.ndarray, labels: np.ndarray, features: np.ndarray, device: torch.device,
                   chunk: int = 4096):
    """For a selected subset (pool positions): its facility-location value, averaged over classes,
    and CRAIG-style weights, i.e. for each selected example the number of same-class pool
    examples whose most similar selected example it is (Mirzasoleiman et al., 2020).

    Returns (fl_value, weights) with weights aligned to `pos` and scaled to mean 1.
    """
    pos = np.asarray(pos)
    weights = np.zeros(len(pos), dtype=np.float64)
    values = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        sel = np.flatnonzero(labels[pos] == c)  # positions inside `pos` of this class's picks
        if len(sel) == 0:
            continue
        z = F.normalize(torch.from_numpy(features[idx]).to(device).float(), dim=1)
        zs = F.normalize(torch.from_numpy(features[pos[sel]]).to(device).float(), dim=1)
        counts = torch.zeros(len(sel), device=device)
        tot = 0.0
        for i in range(0, len(idx), chunk):
            best, arg = (z[i:i + chunk] @ zs.T).add_(1).mul_(0.5).max(1)
            tot += float(best.sum())
            counts += torch.bincount(arg, minlength=len(sel)).float()
        values.append(tot / len(idx))
        weights[sel] = counts.cpu().numpy()
    return float(np.mean(values)), weights / weights.mean()
