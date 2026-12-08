"""Quick correctness checks of the selection code on random data (CPU, a few seconds, no CIFAR-10).

    python selftest.py

Checks that (1) the vectorised greedy picks the same examples as a slow reference greedy written
straight from the definition of the objective, for the modular and the concave bonus, with and
without a candidate set; (2) both objectives are monotone submodular on random subsets;
(3) the limits behave: λ = 0 is plain FL and a huge λ is top-k; (4) the pre-filter only picks
candidates; (5) coverage weights count every pool example exactly once; (6) stochastic greedy
picks k distinct candidates and gets close to the dense greedy's FL value; (7) the loss-trajectory
scores: a straight-line loss curve has zero detrended variance, NaN epochs are ignored.
"""
import itertools

import numpy as np
import torch

from fcs.scores import trajectory_scores
from fcs.select import (Method, coverage_stats, direction_score, fl_value, greedy_fl, select_subset, similarity,
                        stochastic_greedy_fl, value_rank)


def objective(sim, S, scores, lam, k, concave):
    """f(S) for one class, straight from the definition."""
    if not S:
        return 0.0
    fl = sim[:, S].max(1).values.mean().item()
    b = float(scores[S].sum()) / k
    return fl + lam * (b ** 0.5 if concave else b)


def slow_greedy(sim, k, scores, lam, cand, concave):
    S = []
    for _ in range(k):
        best, arg = -1e9, None
        for j in cand:
            if j in S:
                continue
            g = objective(sim, S + [j], scores, lam, k, concave) - objective(sim, S, scores, lam, k, concave)
            if g > best + 1e-12:
                best, arg = g, j
        S.append(arg)
    return S


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n, k = 60, 12
    feats = torch.randn(n, 16, dtype=torch.float64)
    sim_all = similarity(feats).double()
    scores = torch.from_numpy(rng.random(n))

    # (1) vectorised greedy == reference greedy
    for concave, lam, use_cand in itertools.product([False, True], [0.0, 0.05, 0.5], [False, True]):
        cand = sorted(rng.choice(n, 30, replace=False).tolist()) if use_cand else list(range(n))
        cols = torch.tensor(cand) if use_cand else None
        sim = sim_all[:, cand] if use_cand else sim_all
        fast = greedy_fl(sim, k, scores, lam, cols, concave=concave)
        slow = slow_greedy(sim_all, k, scores, lam, cand, concave)
        assert fast == slow, (concave, lam, use_cand, fast, slow)
    print("ok  greedy matches the reference greedy (modular and concave bonus, with and without candidates)")

    # (2) monotone submodular: gain(e | A) >= gain(e | B) >= 0 for A subset of B
    for concave in (False, True):
        for _ in range(300):
            B = rng.choice(n, rng.integers(1, 15), replace=False).tolist()
            A = B[:rng.integers(0, len(B))]
            e = int(rng.choice([j for j in range(n) if j not in B]))
            f = lambda S: objective(sim_all, S, scores, 0.3, k, concave)  # noqa: E731
            ga, gb = f(A + [e]) - f(A), f(B + [e]) - f(B)
            assert gb >= -1e-12 and ga >= gb - 1e-12, (concave, ga, gb)
    print("ok  objective is monotone submodular on 600 random (A, B, e) triples")

    # (3) limits and (4) pre-filter, through select_subset on two classes
    labels = np.repeat([0, 1], n)
    f2 = torch.randn(2 * n, 16).numpy()
    rank = value_rank(labels, rng.random(2 * n))
    dev = torch.device("cpu")
    fl = select_subset(Method("fl"), 0.2, labels, rank, f2, dev)
    assert np.array_equal(fl, select_subset(Method("combined", "hard", 0.0), 0.2, labels, rank, f2, dev))
    for d, m in (("hard", 0.5), ("easy", 0.5), ("mid", 0.25)):
        top = select_subset(Method("topk", d, m=m), 0.2, labels, rank, f2, dev)
        big = select_subset(Method("combined", d, 1e6, m=m), 0.2, labels, rank, f2, dev)
        assert np.array_equal(top, big), d
        pf = select_subset(Method("prefilter", d, m=m), 0.2, labels, rank, f2, dev)
        for c in (0, 1):
            idx = np.flatnonzero(labels == c)
            s = direction_score(rank[idx], d, m)
            allowed = set(idx[np.argsort(-s, kind="stable")[:int(round(0.4 * len(idx)))]].tolist())
            assert set(pf[labels[pf] == c].tolist()) <= allowed
    print("ok  λ = 0 gives FL, a huge λ gives top-k, and the pre-filter picks only from its candidates")

    # (5) coverage weights
    val, w = coverage_stats(fl, labels, f2, dev)
    assert abs(w.mean() - 1) < 1e-9 and abs(w.sum() * (2 * n) / len(fl) - 2 * n) < 1e-6 and 0 < val <= 1
    print("ok  coverage weights sum to the pool size (before scaling to mean 1)")
    # (6) stochastic greedy
    feats = torch.randn(400, 16)
    sim = similarity(feats)
    cand = torch.tensor(sorted(rng.choice(400, 200, replace=False).tolist()))
    sg = stochastic_greedy_fl(feats, 40, cols=cand, gen=torch.Generator().manual_seed(0))
    assert len(set(sg)) == 40 and set(sg) <= set(cand.tolist())
    dense = greedy_fl(sim[:, cand], 40, cols=cand)
    assert fl_value(sim, sg) >= 0.97 * fl_value(sim, dense), (fl_value(sim, sg), fl_value(sim, dense))
    assert np.array_equal(select_subset(Method("prefilter", "easy", solver="stochastic"), 0.2, labels, rank, f2, dev, seed=1),
                          select_subset(Method("prefilter", "easy", solver="stochastic"), 0.2, labels, rank, f2, dev, seed=1))
    print("ok  stochastic greedy: k distinct candidates, FL value within 3% of dense greedy, reproducible per seed")

    # (7) loss-trajectory scores
    t = np.arange(20, dtype=float)
    traj = np.stack([3 - 0.1 * t, 1 + 0.5 * np.sin(t), np.full(20, 2.0)], 1)
    traj[5, 0] = np.nan
    sc = trajectory_scores(traj)
    assert abs(sc["lossdvar"][0]) < 1e-12 and sc["lossvar"][0] > 0 and abs(sc["lossvar"][2]) < 1e-12
    assert sc["lossdvar"][1] > 0.05 and abs(sc["loss"][0] - np.nanmean(traj[:, 0])) < 1e-12
    print("ok  trajectory scores: a straight line has zero detrended variance; NaN epochs ignored")
    print("all checks passed")


if __name__ == "__main__":
    main()
