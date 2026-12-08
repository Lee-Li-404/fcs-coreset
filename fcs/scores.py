"""Difficulty scores from the proxy's per-epoch training-loss trajectory (loss_traj in proxy.npz).

    loss      mean training loss over epochs (high = hard)
    lossvar   variance of the training loss over epochs (Data Maps-style "variability")
    lossdvar  variance of the residuals after fitting a straight line to each example's loss curve,
              so a steady decrease (which every learnable example has) does not count as fluctuation

Epochs in which an example was not drawn (drop_last) are NaN and ignored.
"""
from __future__ import annotations

import numpy as np

TRAJ_SCORES = ("loss", "lossvar", "lossdvar")


def trajectory_scores(traj: np.ndarray, chunk: int = 8192) -> dict[str, np.ndarray]:
    """traj: [epochs, n] training losses. Returns {name: [n] float64} for TRAJ_SCORES."""
    traj = np.asarray(traj, dtype=np.float64)
    e, n = traj.shape
    out = {k: np.empty(n) for k in TRAJ_SCORES}
    t = np.arange(e, dtype=np.float64)[:, None]
    for i in range(0, n, chunk):
        y = traj[:, i:i + chunk]
        ok = ~np.isnan(y)
        cnt = ok.sum(0).clip(min=1)
        y0 = np.where(ok, y, 0.0)
        mean = y0.sum(0) / cnt
        var = (np.where(ok, (y - mean) ** 2, 0.0)).sum(0) / cnt
        # per-column least-squares line y = a + b t over the observed epochs
        tm = (np.where(ok, t, 0.0)).sum(0) / cnt
        dt = np.where(ok, t - tm, 0.0)
        b = (dt * np.where(ok, y - mean, 0.0)).sum(0) / np.maximum((dt ** 2).sum(0), 1e-12)
        resid = np.where(ok, (y - mean) - b * dt, 0.0)
        out["loss"][i:i + chunk] = mean
        out["lossvar"][i:i + chunk] = var
        out["lossdvar"][i:i + chunk] = (resid ** 2).sum(0) / cnt
    return out
