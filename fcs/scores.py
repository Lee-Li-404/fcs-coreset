"""Difficulty scores computed from the per-epoch loss trajectories saved by traj.py.

All scores are per example, larger = harder / more unstable, and are turned into a within-class
rank in [0, 1] by fcs.select.value_rank before they enter the selection objective.

  mean_loss   mean training loss over the epochs in which the example was presented
  loss_var    variance of the loss over those epochs (around its mean)
  loss_var_dt variance of the residual after a least-squares line a + b*epoch is fitted to the
              example's own loss trajectory and subtracted ("detrended" loss variance)
  loss_var_ma the same with a centred moving average (window 9) as the trend instead of a line
  confidence  Dataset Cartography (Swayamdipta et al., 2020): mean probability of the true class,
              p_true = exp(-loss)                       (LOW = hard; unconfidence = 1 - confidence)
  variability Dataset Cartography: standard deviation of p_true over epochs
  dyn_unc     Dynamic uncertainty (He et al., 2024): the standard deviation of p_true inside a
              sliding window of 10 epochs, averaged over all windows
"""
from __future__ import annotations

import numpy as np

SCORE_NAMES = ("mean_loss", "loss_var", "loss_var_dt", "loss_var_ma", "unconfidence", "variability",
               "dyn_unc")


def _masked_mean(a: np.ndarray, m: np.ndarray, axis: int = 0) -> np.ndarray:
    return (a * m).sum(axis) / np.maximum(m.sum(axis), 1)


def linear_detrend(L: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Residuals of a per-column least-squares line fitted on the observed entries.
    L: [E, n] values (anything where M is 0), M: [E, n] 1 = observed. Returns [E, n] (0 where unobserved)."""
    E = L.shape[0]
    t = np.arange(E, dtype=np.float64)[:, None]
    cnt = np.maximum(M.sum(0), 1)
    tbar = (M * t).sum(0) / cnt
    lbar = (M * L).sum(0) / cnt
    dt = (t - tbar) * M
    slope = (dt * (L - lbar)).sum(0) / np.maximum((dt * dt).sum(0), 1e-12)
    return (L - (lbar + slope * (t - tbar))) * M


def moving_average_detrend(L: np.ndarray, M: np.ndarray, window: int = 9) -> np.ndarray:
    """Residuals around a centred moving average over the observed entries (shrinking at the ends)."""
    E = L.shape[0]
    h = window // 2
    cs = np.concatenate([np.zeros((1,) + L.shape[1:]), np.cumsum(L * M, 0)])
    cm = np.concatenate([np.zeros((1,) + L.shape[1:]), np.cumsum(M, 0)])
    lo = np.clip(np.arange(E) - h, 0, E)
    hi = np.clip(np.arange(E) + h + 1, 0, E)
    trend = (cs[hi] - cs[lo]) / np.maximum(cm[hi] - cm[lo], 1)
    return (L - trend) * M


def trajectory_scores(loss_traj: np.ndarray, window: int = 10) -> dict[str, np.ndarray]:
    """loss_traj: [E, n], NaN where the example was not presented in that epoch."""
    L = np.asarray(loss_traj, dtype=np.float64)
    M = np.isfinite(L).astype(np.float64)
    L = np.where(M > 0, L, 0.0)
    out = {}
    mean = _masked_mean(L, M)
    out["mean_loss"] = mean
    out["loss_var"] = _masked_mean((L - mean) ** 2 * M, M)
    out["loss_var_dt"] = _masked_mean(linear_detrend(L, M) ** 2, M)
    out["loss_var_ma"] = _masked_mean(moving_average_detrend(L, M) ** 2, M)
    P = np.exp(-L) * M
    conf = _masked_mean(P, M)
    out["unconfidence"] = 1.0 - conf
    out["variability"] = np.sqrt(_masked_mean((P - conf) ** 2 * M, M))
    E = L.shape[0]
    w = min(window, E)
    stds = []
    for s in range(E - w + 1):
        m = M[s:s + w]
        p = P[s:s + w]
        mu = _masked_mean(p, m)
        stds.append(np.sqrt(_masked_mean((p - mu) ** 2 * m, m)))
    out["dyn_unc"] = np.mean(stds, 0)
    return out


def forgetting_counts(correct_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forgetting events (correct -> incorrect between consecutive presentations) and the
    never-learned mask, recomputed from a saved correctness trajectory (255 = not presented)."""
    C = np.asarray(correct_traj)
    n = C.shape[1]
    prev = np.zeros(n, dtype=bool)
    ever = np.zeros(n, dtype=bool)
    forgets = np.zeros(n, dtype=np.int32)
    for e in range(C.shape[0]):
        seen = C[e] != 255
        cur = C[e] == 1
        forgets += (seen & prev & ~cur)
        prev = np.where(seen, cur, prev)
        ever |= (seen & cur)
    return forgets, ~ever


def spearman_within_class(a: np.ndarray, b: np.ndarray, labels: np.ndarray) -> float:
    """Spearman rank correlation computed inside each class and averaged over classes."""
    def rk(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        # average ranks over ties
        vs = v[order]
        i = 0
        while i < len(vs):
            j = i
            while j + 1 < len(vs) and vs[j + 1] == vs[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2
            i = j + 1
        return r
    vals = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        ra, rb = rk(np.asarray(a[idx], dtype=np.float64)), rk(np.asarray(b[idx], dtype=np.float64))
        if ra.std() == 0 or rb.std() == 0:
            continue
        vals.append(np.corrcoef(ra, rb)[0, 1])
    return float(np.mean(vals)) if vals else float("nan")
