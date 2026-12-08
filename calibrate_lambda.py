"""Day 3 check, no training: does the λ grid actually span FL ... top-k?

For each λ, selects the subset (both directions) and reports its overlap with the pure-FL subset
and with the top-k subset, plus the mean forgetting rank. A useful grid moves smoothly from
"mostly FL" to "mostly top-k". It then suggests four λ whose mean overlap with top-k is closest to
30%, 50%, 70% and 90%.

    python calibrate_lambda.py --work-dir work            # look only
    python calibrate_lambda.py --work-dir work --save     # save the suggested grid
    python calibrate_lambda.py --work-dir work --save 0.01 0.03 0.1 0.3   # save your own grid

--save writes <work-dir>/lambdas.json. run.py and analyze.py use that grid from then on, on every
machine that shares the work folder. Do this before Phase A; it refuses once Phase A has results.
"""
import argparse
from pathlib import Path

import numpy as np

from fcs import configs as C
from fcs.select import Method, coverage_stats, select_subset
from fcs.utils import get_device, write_json_atomic
from run import load_proxy

TARGETS = (0.3, 0.5, 0.7, 0.9)


def suggest(lams: list[float], overlap: dict[float, float]) -> list[float]:
    """For each target overlap with top-k, the closest λ not already picked."""
    picked: list[float] = []
    for t in TARGETS:
        rest = [lam for lam in lams if lam not in picked]
        picked.append(min(rest, key=lambda lam: abs(overlap[lam] - t)))
    return sorted(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--budgets", type=float, nargs="+", default=list(C.BUDGETS))
    ap.add_argument("--lambdas", type=float, nargs="+",
                    default=[0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 1, 3])
    ap.add_argument("--save", type=float, nargs="*", default=None,
                    help="write lambdas.json: no values = the suggested grid, or give 4 values")
    ap.add_argument("--force", action="store_true", help="save even if Phase A results exist")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    work = Path(args.work_dir)
    grid, src = C.use_grid(work)
    device = get_device(args.device)
    proxy = load_proxy(work)
    labels, rank, feats = proxy["labels"], proxy["rank_full"], proxy["features"]

    def sel(m, b):
        return set(select_subset(m, b, labels, rank, feats, device).tolist())

    def cover(s):  # facility-location value of a subset, averaged over classes
        return coverage_stats(np.array(sorted(s)), labels, feats, device)[0]

    print(f"current grid: {grid} (from {src})\n")
    ov_topk: dict[float, list[float]] = {lam: [] for lam in args.lambdas}
    rows = []
    for b in args.budgets:
        fl = sel(Method("fl"), b)
        fl_cov = cover(fl)
        print(f"budget {b:.0%}  (subset size {len(fl)})   'coverage kept' = FL value relative to pure FL")
        print(f"  {'direction':>9} {'λ':>7} {'overlap FL':>11} {'overlap top-k':>14} {'mean rank':>10} {'coverage kept':>14}")
        for d in C.DIRECTIONS:
            topk = sel(Method("topk", d), b)
            for lam in list(args.lambdas) + [float("inf")]:
                s = topk if lam == float("inf") else sel(Method("combined", d, lam), b)
                o = len(s & topk) / len(s)
                if lam != float("inf"):
                    ov_topk[lam].append(o)
                mr = rank[list(s)].mean()
                ck = cover(s) / fl_cov
                rows.append({"budget": b, "direction": d, "lam": lam, "overlap_fl": len(s & fl) / len(s),
                             "overlap_topk": o, "mean_rank": mr, "coverage_kept": ck})
                name = "top-k" if lam == float("inf") else f"{lam:g}"
                print(f"  {d:>9} {name:>7} {len(s & fl) / len(s):>11.0%} {o:>14.0%} {mr:>10.2f} {ck:>14.1%}")
        print()
    import csv
    out_csv = work / "analysis" / "lambda_tradeoff.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}\n")

    mean_ov = {lam: float(np.mean(v)) for lam, v in ov_topk.items()}
    print("mean overlap with top-k (all budgets and directions):")
    for lam in args.lambdas:
        print(f"  λ={lam:<7g} {mean_ov[lam]:.0%}")
    sug = suggest(args.lambdas, mean_ov)
    print(f"\nsuggested grid (targets {', '.join(f'{t:.0%}' for t in TARGETS)}): {tuple(sug)}")

    if args.save is None:
        print("Not saved. Re-run with --save to use it (or --save v1 v2 v3 v4 for your own).")
        return
    new = sorted(args.save) if args.save else sug
    if len(new) != 4:
        raise SystemExit(f"--save needs exactly 4 values, got {new}")
    res_dir = work / "results"
    started = res_dir.exists() and any(res_dir.glob("*_combined_*.json"))
    if started and tuple(new) != tuple(grid) and not args.force:
        raise SystemExit("Phase A already has combined-method results; changing the grid now mixes "
                         "grids. Use --force only if you will discard those results.")
    write_json_atomic(work / "lambdas.json", {"lambdas": new, "mean_overlap_topk": mean_ov})
    print(f"saved {tuple(new)} to {work / 'lambdas.json'}")


if __name__ == "__main__":
    main()
