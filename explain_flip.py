"""Why does the best difficulty direction flip with the budget? Analysis of the selected subsets,
no training. Uses <work-dir>/proxy/proxy.npz and the cached subsets in <work-dir>/subsets/.

    python explain_flip.py --work-dir work [--data-dir data]

For each budget it compares the pre-filter easy / hard subsets with FL and random:
  - forgetting statistics of the selected examples
  - redundancy: mean similarity of each selected example to its nearest other selected example
  - coverage of the class by the subset (FL value), overall, for the easy and hard halves of the
    class, and per difficulty decile
(kNN label agreement is not used: the proxy memorized its training labels, so its features of
training images cluster by label and neighbours almost always agree.)
Writes analysis/flip.md, fig6_coverage_by_difficulty.png and, if CIFAR-10 is available in
--data-dir, fig7_hardest_kept.png (the hardest examples the hard pre-filter keeps at 10%).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fcs.select import forgetting_rank  # noqa: E402

ORANGE, BLUE = "#eb6834", "#2a78d6"
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def class_stats(z, labels, rank, pos):
    """Per-class coverage (mean over class points of max similarity to the subset, (1+cos)/2),
    coverage per difficulty decile, and redundancy of the subset."""
    sel = np.zeros(len(labels), bool)
    sel[pos] = True
    cov_pts = np.empty(len(labels), dtype=np.float32)
    red = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        s_idx = idx[sel[idx]]
        sim = (z[idx] @ z[s_idx].T + 1) / 2
        cov_pts[idx] = sim.max(1).values.numpy()
        ss = (z[s_idx] @ z[s_idx].T + 1) / 2
        ss.fill_diagonal_(-1)
        red.append(ss.max(1).values.numpy())
    deciles = np.minimum((rank * 10).astype(int), 9)
    by_dec = np.array([cov_pts[deciles == d].mean() for d in range(10)])
    return cov_pts.mean(), by_dec, float(np.concatenate(red).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    work = Path(args.work_dir)
    out = work / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    p = np.load(work / "proxy" / "proxy.npz")
    labels, forgets = p["labels"], p["forgets_full"]
    rank = forgetting_rank(labels, forgets, p["never_full"], p["loss_full"])
    z = F.normalize(torch.from_numpy(p["features"].astype(np.float32)), dim=1)

    methods = [("random_s0", "Random", MUTED, "--"), ("fl", "FL", INK, "-"),
               ("prefilter_easy", "Pre-filter easy", ORANGE, "-"), ("prefilter_hard", "Pre-filter hard", BLUE, "-")]
    lines = ["# Why the best direction flips with the budget", "",
             "No training: statistics of the cached subsets (seed 0) on the 60-epoch proxy.", "",
             f"Pool: {len(labels)} images. Never forgotten: {(forgets == 0).mean():.1%}.", "",
             "Coverage = mean over class points of the similarity (1+cos)/2 to the nearest selected example "
             "(the FL value). Redundancy = mean similarity of a selected example to its nearest other "
             "selected example.", "",
             "| Budget | Subset | Mean forgets | Never forgotten | Coverage (all) | Coverage (easy half) | "
             "Coverage (hard half) | Redundancy |",
             "|---|---|---|---|---|---|---|---|"]
    curves = {}
    for b in (0.1, 0.3):
        for key, name, color, ls in methods:
            f = work / "subsets" / f"b{b:g}_{key}.npz"
            if not f.exists():
                continue
            pos = np.load(f)["pos"]
            cov, by_dec, red = class_stats(z, labels, rank, pos)
            curves[(b, name)] = (by_dec, color, ls)
            lines.append(f"| {b:.0%} | {name} | {forgets[pos].mean():.2f} | {(forgets[pos] == 0).mean():.1%} | "
                         f"{cov:.4f} | {by_dec[:5].mean():.4f} | {by_dec[5:].mean():.4f} | {red:.4f} |")
    lines.append("")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, b in zip(axes, (0.1, 0.3)):
        for (bb, name), (by_dec, color, ls) in curves.items():
            if bb == b:
                ax.plot(range(10), by_dec, color=color, ls=ls, lw=2, marker="o", ms=4, label=name)
        ax.set_xticks(range(10))
        ax.set_xlabel("Forgetting-rank decile of pool points (0 = easiest)")
        ax.set_title(f"Budget {b:.0%}", loc="left", color=INK)
    axes[0].set_ylabel("Coverage: similarity to nearest selected")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig6_coverage_by_difficulty.png", bbox_inches="tight")
    plt.close(fig)

    # hardest examples the hard pre-filter keeps at 10%, with the majority label of their neighbours
    try:
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(args.data_dir, train=True, download=False)
        pos = np.load(work / "subsets" / "b0.1_prefilter_hard.npz")["pos"]
        fig, axes = plt.subplots(10, 6, figsize=(7.2, 13))
        for c in range(10):
            pc = pos[labels[pos] == c]
            pc = pc[np.argsort(-rank[pc])][:6]  # hardest first
            for j, i in enumerate(pc):
                ax = axes[c, j]
                ax.imshow(ds.data[p["pool_idx"][i]])
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"forgotten {forgets[i]}x", fontsize=7, color=MUTED)
                for sp in ax.spines.values():
                    sp.set_visible(False)
            axes[c, 0].set_ylabel(CLASSES[c], fontsize=9, color=INK)
        fig.suptitle("Hardest examples kept by the hard pre-filter at 10% (label on the left)",
                     fontsize=10, color=INK)
        fig.tight_layout()
        fig.savefig(out / "fig7_hardest_kept.png", bbox_inches="tight")
        plt.close(fig)
    except (RuntimeError, FileNotFoundError, ImportError) as e:
        print(f"skipping fig7 (CIFAR-10 not found in {args.data_dir}): {e}")

    (out / "flip.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}/flip.md, fig6_coverage_by_difficulty.png, fig7_hardest_kept.png")


if __name__ == "__main__":
    main()
