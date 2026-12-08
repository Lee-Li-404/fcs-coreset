"""What does each method actually select? Qualitative analysis of the subsets, no training.

For each budget it selects (or loads from <work-dir>/subsets/) the subsets of random, FL, top-k
easy / hard, top-k mid, FL + mid bonus and the pre-filter, using the settings chosen on validation
when those runs exist (else the presentation settings), and writes to <work-dir>/analysis/qualitative/:

  qualitative.md             per method: mean difficulty rank, share of never-forgotten / never-learned
                             examples, coverage (FL value), redundancy, and overlap between methods
  q1_rank_hist_b<B>.png      difficulty rank of the selected examples, one panel per method
  q2_coverage_vs_rank.png    coverage (FL value) against mean difficulty rank, every method and budget
  q3_grid_b<B>_<class>.png   selected images of one class per method (needs CIFAR-10 in --data-dir)
  q4_coverage_swap_b<B>.png  what coverage changes: images FL + mid adds and drops vs top-k mid

    python qualitative.py --work-dir work --data-dir data
    python qualitative.py --budgets 0.1 --classes cat dog
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fcs import configs as C  # noqa: E402
from fcs.select import Method  # noqa: E402
from fcs.utils import get_device  # noqa: E402
from run import get_subset, load_proxy  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
BLUE = "#2a78d6"
# Presentation settings, used when the validation runs that choose them are missing.
DEFAULT_MID = {0.1: (0.5, 0.02), 0.3: (0.75, 0.01)}
DEFAULT_PREFILTER = {0.1: "easy", 0.3: "hard"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def methods_for(budget: float, results: dict) -> dict[str, Method]:
    try:
        cm = C.choose_mid(results, budget)
        m, lam = cm["m"], cm["lam"]
    except RuntimeError:
        m, lam = DEFAULT_MID.get(budget, (0.5, 0.01))
    try:
        pf = C.choose(results, budget)["best_prefilter"]
    except RuntimeError:
        pf = DEFAULT_PREFILTER.get(budget, "easy")
    return {
        "Random": Method("random"),
        "FL": Method("fl"),
        "Top-k easy": Method("topk", "easy"),
        "Top-k hard": Method("topk", "hard"),
        f"Top-k mid (m={m:g})": Method("topk", "mid", m=m),
        f"FL + mid (m={m:g}, λ={lam:g})": Method("combined", "mid", lam, m=m),
        f"Pre-filter {pf}": Method("prefilter", pf),
    }


def class_fl_and_redundancy(pos, labels, feats, device):
    """Mean over classes of: FL value (mean best similarity of each class example to the subset)
    and redundancy (mean similarity of each selected example to its nearest other selected one)."""
    fl, red = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        sel = pos[labels[pos] == c]
        z = F.normalize(torch.from_numpy(feats[idx]).to(device).float(), dim=1)
        zs = F.normalize(torch.from_numpy(feats[sel]).to(device).float(), dim=1)
        fl.append(float(((z @ zs.T + 1) / 2).max(1).values.mean()))
        ss = (zs @ zs.T + 1) / 2
        ss.fill_diagonal_(-1)
        red.append(float(ss.max(1).values.mean()))
    return float(np.mean(fl)), float(np.mean(red))


def image_grid(ax_row, imgs, title):
    for ax, im in zip(ax_row, imgs):
        ax.imshow(im)
    for ax in ax_row:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax_row[0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=8, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--budgets", type=float, nargs="+", default=list(C.BUDGETS))
    ap.add_argument("--classes", nargs="+", default=["cat", "airplane"])
    ap.add_argument("--per-row", type=int, default=12, help="images per method in the grids")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    work = Path(args.work_dir)
    C.use_grid(work)
    out = work / "analysis" / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    res_dir = work / "results"
    results = C.load_results(res_dir) if res_dir.exists() else {}
    device = get_device(args.device)
    proxy = load_proxy(work)
    labels, rank, feats = proxy["labels"], proxy["rank_full"], proxy["features"]
    never_forgot = (proxy["forgets_full"] == 0) & ~proxy["never_full"]

    images = None
    try:
        from torchvision.datasets import CIFAR10
        images = CIFAR10(args.data_dir, train=True, download=False).data[proxy["pool_idx"]]
    except Exception as e:  # noqa: BLE001
        print(f"CIFAR-10 not found in {args.data_dir} ({e.__class__.__name__}): skipping image grids")

    lines = ["# What each method selects", "",
             "Difficulty rank: within-class forgetting rank, 0 = easiest, 1 = hardest. Coverage: mean over "
             "pool examples of the similarity to the most similar selected example of the same class (FL "
             "value, higher = better covered). Redundancy: mean similarity of a selected example to its "
             "nearest other selected example (higher = more near-duplicates).", ""]
    scatter = []
    for b in args.budgets:
        ms = methods_for(b, results)
        subsets = {}
        for name, meth in ms.items():
            pos, _ = get_subset(C.RunConfig(b, meth, 0), proxy, work, device)
            subsets[name] = np.asarray(pos)
        lines += [f"## Budget {b:.0%}", "",
                  "| Method | Mean rank | Never forgotten | Never learned | Coverage | Redundancy |",
                  "|---|---|---|---|---|---|"]
        for name, pos in subsets.items():
            fl, red = class_fl_and_redundancy(pos, labels, feats, device)
            scatter.append((b, name, rank[pos].mean(), fl))
            lines.append(f"| {name} | {rank[pos].mean():.3f} | {never_forgot[pos].mean():.1%} | "
                         f"{proxy['never_full'][pos].mean():.1%} | {fl:.4f} | {red:.4f} |")
        names = list(subsets)
        lines += ["", "Overlap (share of the row method's subset also picked by the column method):", "",
                  "| | " + " | ".join(f"({i + 1})" for i in range(len(names))) + " |",
                  "|---|" + "---|" * len(names)]
        for i, a in enumerate(names):
            sa = set(subsets[a].tolist())
            row = [f"{len(sa & set(subsets[c].tolist())) / len(sa):.0%}" for c in names]
            lines.append(f"| ({i + 1}) {a} | " + " | ".join(row) + " |")
        lines.append("")

        # q1: rank histograms
        fig, axes = plt.subplots(1, len(names), figsize=(2.1 * len(names), 2.2), sharey=True)
        for ax, name in zip(axes, names):
            ax.hist(rank[subsets[name]], bins=20, range=(0, 1), color=BLUE, edgecolor="white", linewidth=0.5)
            ax.set_title(name, fontsize=8)
            ax.set_xlabel("difficulty rank")
        axes[0].set_ylabel("selected examples")
        fig.suptitle(f"Difficulty of the selected examples, budget {b:.0%}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"q1_rank_hist_b{b:g}.png")
        plt.close(fig)

        if images is None:
            continue
        rng = np.random.default_rng(0)
        for cname in args.classes:
            c = CLASSES.index(cname)
            fig, axes = plt.subplots(len(names), args.per_row,
                                     figsize=(0.75 * args.per_row + 1.8, 0.8 * len(names)))
            for r, name in enumerate(names):
                sel = subsets[name][labels[subsets[name]] == c]
                pick = rng.choice(sel, size=min(args.per_row, len(sel)), replace=False)
                pick = pick[np.argsort(rank[pick])]  # easiest on the left
                image_grid(axes[r], images[pick], name)
            fig.suptitle(f"{cname}, budget {b:.0%}: random sample of the selected images, easiest left",
                         fontsize=9)
            fig.subplots_adjust(left=0.2, wspace=0.05, hspace=0.1)
            fig.savefig(out / f"q3_grid_b{b:g}_{cname}.png", bbox_inches="tight")
            plt.close(fig)

        # q4: what coverage changes relative to difficulty alone
        fm = next(n for n in names if n.startswith("FL + mid"))
        tm = next(n for n in names if n.startswith("Top-k mid"))
        added = np.setdiff1d(subsets[fm], subsets[tm])
        dropped = np.setdiff1d(subsets[tm], subsets[fm])
        rows = []
        for c in range(10):
            a, d = added[labels[added] == c], dropped[labels[dropped] == c]
            if len(a) and len(d):
                rows.append((c, rng.choice(a, min(6, len(a)), replace=False),
                             rng.choice(d, min(6, len(d)), replace=False)))
        if rows:
            fig, axes = plt.subplots(len(rows), 12, figsize=(10, 0.85 * len(rows)), squeeze=False)
            for r, (c, a, d) in enumerate(rows):
                imgs = list(images[a]) + [np.ones_like(images[0]) * 255] * (6 - len(a)) + \
                    list(images[d]) + [np.ones_like(images[0]) * 255] * (6 - len(d))
                image_grid(axes[r], imgs, CLASSES[c])
            axes[0][2].set_title("added by coverage", fontsize=8)
            axes[0][8].set_title("dropped (only in top-k mid)", fontsize=8)
            fig.suptitle(f"{fm} vs {tm}, budget {b:.0%}", fontsize=9)
            fig.subplots_adjust(left=0.1, wspace=0.05, hspace=0.1)
            fig.savefig(out / f"q4_coverage_swap_b{b:g}.png", bbox_inches="tight")
            plt.close(fig)
        lines += [f"FL + mid vs top-k mid at {b:.0%}: coverage swaps {len(added)} of {len(subsets[fm])} examples; "
                  f"mean rank of added {rank[added].mean():.3f}, of dropped {rank[dropped].mean():.3f}."
                  if len(added) else f"FL + mid and top-k mid pick the same subset at {b:.0%}.", ""]

    # q2: coverage vs mean rank
    fig, ax = plt.subplots(figsize=(6, 4))
    for b, marker in zip(args.budgets, "os^Dv"):
        pts = [p for p in scatter if p[0] == b]
        ax.scatter([p[2] for p in pts], [p[3] for p in pts], marker=marker, color=BLUE, s=28,
                   label=f"budget {b:.0%}")
        for _, name, x, y in pts:
            ax.annotate(name.split(" (")[0], (x, y), fontsize=7, color=MUTED, xytext=(3, 3),
                        textcoords="offset points")
    ax.set_xlabel("mean difficulty rank of the subset")
    ax.set_ylabel("coverage (FL value)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "q2_coverage_vs_rank.png")
    plt.close(fig)

    (out / "qualitative.md").write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
