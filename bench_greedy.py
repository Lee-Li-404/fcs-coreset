"""How greedy facility-location selection scales with class size n (no training).

Compares, at budget k = budget * n per class:
  dense       our greedy: all candidate gains at once from the stored [n, n] similarity matrix
  lazy        lazy greedy (Minoux): exact, same subset as dense; similarity columns computed on demand
  stochastic  stochastic greedy (Mirzasoleiman et al. 2015): each step scores (m/k)·ln(1/eps)
              random candidates; columns computed on demand
and each of them on a random 40% candidate set ("+pf", the pre-filter). Records time, peak GPU
memory, and FL value relative to dense greedy on the full candidate set.

Features: if <work-dir>/proxy/proxy.npz exists, n points are sampled from the real proxy features
of the whole pool (45k, all classes; beyond that, resampled with small noise). Otherwise random
Gaussian features. Dense and stochastic greedy do the same work whatever the features are; lazy
greedy's speed depends on the data and is close to its worst case on random features.

    python bench_greedy.py                                  # scan n, write CSV + figure
    python bench_greedy.py --n 4500 --budget 0.3            # one size
    python bench_greedy.py --work-dir /content/drive/MyDrive/260d/work
"""
import argparse
import csv
import heapq
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fcs.select import PREFILTER_KEEP, greedy_fl, similarity
from fcs.utils import device_name, get_device, sync


def col_sim(z, cols):
    """(1 + cos) / 2 between all rows of z (normalized) and the columns `cols`: [n, len(cols)]."""
    return (z @ z[cols].T).add_(1).mul_(0.5)


def run_dense(z, k, cols):
    sim = similarity(z, cols)
    return greedy_fl(sim, k, cols=cols)


def run_lazy(z, k, cols):
    """Exact lazy greedy. Upper bounds in a heap; a popped bound is re-evaluated against the
    current coverage and accepted if it still beats the next bound."""
    n = z.shape[0]
    # With nothing chosen the gain of j is mean_i sim_ij = (1 + z_j · mean(z)) / 2.
    init = ((z[cols] @ z.mean(0)) + 1) * 0.5
    heap = [(-g, int(j)) for g, j in zip(init.tolist(), cols.tolist())]
    heapq.heapify(heap)
    cur = torch.zeros(n, device=z.device)
    chosen, evals = [], 0
    while len(chosen) < k and heap:
        neg, j = heapq.heappop(heap)
        col = (z @ z[j]).add_(1).mul_(0.5)
        g = float((col - cur).clamp_(min=0).sum()) / n
        evals += 1
        if not heap or g >= -heap[0][0] - 1e-12:
            chosen.append(j)
            cur = torch.maximum(cur, col)
        else:
            heapq.heappush(heap, (-g, j))
    return chosen, evals


def run_stochastic(z, k, cols, eps, gen):
    n, m = z.shape[0], len(cols)
    s = min(m, math.ceil(m / k * math.log(1 / eps)))
    remaining = cols.clone()
    cur = torch.zeros(n, device=z.device)
    chosen = []
    for _ in range(k):
        r = len(remaining)
        pick = torch.randperm(r, generator=gen, device="cpu")[:min(s, r)].to(z.device)
        sample = remaining[pick]
        block = col_sim(z, sample)
        gain = (block - cur[:, None]).clamp_(min=0).sum(0)
        e = int(gain.argmax())
        chosen.append(int(sample[e]))
        cur = torch.maximum(cur, block[:, e])
        keep = torch.ones(r, dtype=torch.bool, device=z.device)
        keep[pick[e]] = False
        remaining = remaining[keep]
    return chosen


def make_features(n, dim, gen, real):
    if real is None:
        return torch.randn(n, dim, generator=gen)
    idx = torch.randint(len(real), (n,), generator=gen) if n > len(real) else torch.randperm(len(real), generator=gen)[:n]
    x = real[idx]
    if n > len(real):  # duplicates: jitter so they are not identical points
        x = x + 0.05 * x.std() * torch.randn(x.shape, generator=gen)
    return x


def fl_value(z, chosen, chunk=4096):
    """Mean over all points of the best similarity to the chosen set, in row chunks."""
    s = torch.tensor(chosen, device=z.device)
    tot = 0.0
    for i in range(0, z.shape[0], chunk):
        tot += float(((z[i:i + chunk] @ z[s].T).add_(1).mul_(0.5)).max(1).values.sum())
    return tot / z.shape[0]


GROWTH = {"dense": 3, "lazy": 2, "stochastic": 2}  # rough time growth exponent in n, to skip early


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 2000, 4500, 10000, 20000, 30000, 40000, 50000])
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--keep", type=float, default=PREFILTER_KEEP)
    ap.add_argument("--eps", type=float, default=0.01, help="stochastic greedy accuracy parameter")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--max-seconds", type=float, default=300, help="skip a method once it would take longer")
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    cuda = device.type == "cuda"
    print(f"device: {device_name(device)}   budget {args.budget:.0%}   pre-filter keep {args.keep:.0%}")
    out_dir = Path(args.work_dir) / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    real = None
    proxy = Path(args.work_dir) / "proxy" / "proxy.npz"
    if proxy.exists():
        import numpy as np
        real = torch.from_numpy(np.load(proxy)["features"].astype(np.float32))
        print(f"features: real proxy features from {proxy} ({len(real)} points)")
    else:
        print("features: random Gaussian (no proxy.npz found)")
    rows, last = [], {}
    methods = [(m, pf) for m in ("dense", "lazy", "stochastic") for pf in (False, True)]
    print(f"{'n':>6} {'k':>5}  {'method':<14} {'time (s)':>9} {'peak GB':>8} {'FL vs dense':>12}  note")

    for n in args.n:
        k = max(1, int(round(args.budget * n)))
        g = torch.Generator().manual_seed(n)
        z = F.normalize(make_features(n, args.dim, g, real).to(device), dim=1)
        all_cols = torch.arange(n, device=device)
        pf_cols = torch.sort(torch.randperm(n, generator=g)[:max(k, int(round(args.keep * n)))])[0].to(device)
        ref = None
        for m, pf in methods:
            name = m + ("+pf" if pf else "")
            cols = pf_cols if pf else all_cols
            row = {"n": n, "k": k, "method": m, "prefilter": pf, "time_s": "", "peak_gb": "",
                   "fl_rel": "", "note": ""}
            prev = last.get(name)
            if prev == "oom":
                row["note"] = "skipped (OOM at smaller n)"
            elif prev and prev[1] * (n / prev[0]) ** GROWTH[m] > args.max_seconds:
                row["note"] = f"skipped (est. {prev[1] * (n / prev[0]) ** GROWTH[m]:.0f}s)"
            else:
                try:
                    if cuda:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                    sync(device)
                    t0 = time.time()
                    if m == "dense":
                        chosen = run_dense(z, k, cols)
                    elif m == "lazy":
                        chosen, evals = run_lazy(z, k, cols)
                        row["note"] = f"{evals / k:.1f} evals/step"
                    else:
                        chosen = run_stochastic(z, k, cols, args.eps, torch.Generator().manual_seed(0))
                    sync(device)
                    dt = time.time() - t0
                    row["time_s"] = round(dt, 3)
                    if cuda:
                        row["peak_gb"] = round((torch.cuda.max_memory_allocated() - base) / 1e9, 3)
                    val = fl_value(z, chosen)
                    if name == "dense":
                        ref = val
                    if name == "lazy" and ref is None:
                        ref = val  # lazy is exact, so it stands in when dense ran out of memory
                    row["fl_rel"] = round(val / ref, 5) if ref else ""
                    last[name] = (n, dt)
                except torch.cuda.OutOfMemoryError:
                    row["note"] = "OOM"
                    last[name] = "oom"
                    if cuda:
                        torch.cuda.empty_cache()
            rows.append(row)
            print(f"{n:>6} {k:>5}  {name:<14} {str(row['time_s']):>9} {str(row['peak_gb']):>8} "
                  f"{str(row['fl_rel']):>12}  {row['note']}", flush=True)
        del z
        print()

    stem = f"greedy_scan_b{args.budget:g}" if len(args.n) > 1 else f"greedy_n{args.n[0]}_b{args.budget:g}"
    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig_path = plot(rows, out_dir / f"{stem}.png", args) if len(args.n) > 1 else None
    print(f"wrote {csv_path}" + (f" and {fig_path}" if fig_path else ""))
    print("Per-class CIFAR-10 has n = 4500 (pool). FL vs dense < 1 means lower coverage than exact greedy;")
    print("for +pf rows that is expected, since they may only pick from 40% of the points.")


def plot(rows, path, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    ink, muted, grid = "#1f1f1e", "#6b6a63", "#e4e3dc"
    color = {"dense": ink, "lazy": "#2a78d6", "stochastic": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, key, ylab in [(axes[0], "time_s", "Greedy time per class (s)"),
                          (axes[1], "peak_gb", "Peak GPU memory (GB)")]:
        for m in ("dense", "lazy", "stochastic"):
            for pf in (False, True):
                pts = [(r["n"], r[key]) for r in rows if r["method"] == m and r["prefilter"] == pf
                       and r[key] != ""]
                if not pts:
                    continue
                x, y = zip(*pts)
                ax.plot(x, y, color=color[m], lw=2, ls="--" if pf else "-", marker="o", ms=5,
                        mfc="white" if pf else color[m], label=m + (" + pre-filter" if pf else ""))
            ooms = [r["n"] for r in rows if r["method"] == m and r["note"] == "OOM"]
            for n in ooms[:1]:
                ax.axvline(n, color=color[m], lw=1, ls=":")
        ax.set_xscale("log")
        if key == "time_s":
            ax.set_yscale("log")
        ax.axvline(4500, color=muted, lw=1, ls="-", alpha=0.5)
        ax.set_xlabel("Points per class n")
        ax.set_ylabel(ylab)
        ax.grid(True, color=grid, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_title(f"Budget {args.budget:.0%}  (grey line: CIFAR-10, dotted: first OOM)", loc="left",
                      fontsize=10, color=ink)
    has_mem = any(r["peak_gb"] != "" for r in rows)
    if not has_mem:
        axes[1].set_visible(False)
    (axes[1] if has_mem else axes[0]).legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
