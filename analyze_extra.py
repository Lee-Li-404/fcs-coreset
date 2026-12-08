"""Summaries of the merged-repo extensions, from <work-dir>/results. Uses whatever exists.

    python analyze_extra.py --work-dir work

Writes to <work-dir>/analysis/:
  extra.md                 budget sweep, loss-trajectory scores, equal-compute random, keep 60%,
                           count / loss-only scores, stochastic greedy
  fig8_budget_sweep.png    validation accuracy against target difficulty m, one line per budget
  fig9_best_m.png          best m (by validation) and the test accuracy of each method against budget
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fcs import configs as C  # noqa: E402
from fcs.select import Method  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
SEQ = ["#9ec5f4", "#6aa5ea", "#2a78d6", "#1d5aa8", "#123a6e"]  # one hue, light -> dark = small -> large
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def cell(results, keys) -> str:
    acc = [100 * results[k]["test_acc"] for k in keys if k in results]
    if not acc:
        return "--"
    s = f"{np.mean(acc):.2f}"
    return s + (f" ± {np.std(acc, ddof=1):.2f}" if len(acc) > 1 else "") + ("" if len(acc) == len(keys) else f" ({len(acc)}/{len(keys)})")


def keys(b, meth, seeds, scores="full"):
    return [C.RunConfig(b, meth, s, scores=scores).run_key for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    work = Path(args.work_dir)
    C.use_grid(work)
    res_dir = work / "results"
    R = C.load_results(res_dir) if res_dir.exists() else {}
    out = work / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    S = C.SEEDS
    L = ["# Merged-repo extensions", "", "Test accuracy (%), mean ± std over seeds; (i/n) = only i of n seeds done.", ""]

    # ---- budget sweep
    sweep_rows = []
    for b in C.SWEEP_BUDGETS:
        for meth in C.sweep_methods():
            k = C.RunConfig(b, meth, 0).run_key
            if k in R:
                m = 0.0 if meth.direction == "easy" else 1.0 if meth.direction == "hard" else meth.m
                sweep_rows.append({"budget": b, "m": m, "lam": meth.lam, "val": R[k]["val_acc"], "test": R[k]["test_acc"]})
    if sweep_rows:
        df = pd.DataFrame(sweep_rows)
        L += ["## Budget sweep (seed 0): validation accuracy by target difficulty m", "",
              "| Budget | λ | " + " | ".join(f"m={m:g}" for m in C.SWEEP_TARGETS) + " |",
              "|---|---|" + "---|" * len(C.SWEEP_TARGETS)]
        for (b, lam), g in df.groupby(["budget", "lam"]):
            vals = {r.m: f"{100 * r.val:.2f}" for r in g.itertuples()}
            L.append(f"| {b:.0%} | {lam:g} | " + " | ".join(vals.get(m, "--") for m in C.SWEEP_TARGETS) + " |")
        L.append("")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for i, (b, g) in enumerate(df.groupby("budget")):
            best = g.groupby("m")["val"].max()
            ax.plot(best.index, 100 * best.values, marker="o", lw=2, ms=6, color=SEQ[i % len(SEQ)], label=f"{b:.0%}")
        ax.set_xlabel("target difficulty m (0 = easy, 1 = hard)")
        ax.set_ylabel("validation accuracy (%), best λ")
        ax.legend(title="budget")
        fig.tight_layout()
        fig.savefig(out / "fig8_budget_sweep.png")
        plt.close(fig)

    final = []
    for b in C.SWEEP_BUDGETS:
        try:
            ch = C.choose_sweep(R, b)
        except RuntimeError:
            continue
        ms = {"Random": Method("random"), "FL": Method("fl"), "FL + bonus(m)": ch["method"],
              "Top-k at m": C.target_method("topk", ch["m"]),
              "Pre-filter at m": C.target_method("prefilter", ch["m"], keep=C.sweep_keep(b))}
        final.append((b, ch, {n: keys(b, m, S) for n, m in ms.items()}))
    if final:
        names = list(final[0][2])
        L += ["## Budget sweep: best m per budget (3 seeds)", "",
              "| Budget | best m | λ | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        for b, ch, ks in final:
            L.append(f"| {b:.0%} | {ch['m']:g} | {ch['lam']:g} | " + " | ".join(cell(R, ks[n]) for n in names) + " |")
        L.append("")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.plot([100 * b for b, _, _ in final], [ch["m"] for _, ch, _ in final], marker="o", lw=2, color=SEQ[2])
        ax.set_xscale("log")
        ax.set_xticks([100 * b for b, _, _ in final], [f"{b:.0%}" for b, _, _ in final])
        ax.set_xlabel("budget")
        ax.set_ylabel("best target difficulty m")
        ax.set_ylim(-0.05, 1.05)
        fig.tight_layout()
        fig.savefig(out / "fig9_best_m.png")
        plt.close(fig)

    # ---- loss-trajectory scores
    rows = []
    for b in C.BUDGETS:
        try:
            ch = C.choose(R, b)
        except RuntimeError:
            continue
        ms = {f"Pre-filter {ch['best_prefilter']}": Method("prefilter", ch["best_prefilter"])}
        try:
            cm = C.choose_mid(R, b)
            ms[f"FL + mid (m={cm['m']:g})"] = Method("combined", "mid", cm["lam"], m=cm["m"])
            ms[f"Top-k mid (m={cm['m']:g})"] = Method("topk", "mid", m=cm["m"])
        except RuntimeError:
            pass
        for n, m in ms.items():
            cells = [cell(R, keys(b, m, S, sc)) for sc in ("full",) + C.TRAJ_SCORES]
            if any(c != "--" for c in cells[1:]):
                rows.append(f"| {b:.0%} | {n} | " + " | ".join(cells) + " |")
    if rows:
        L += ["## Difficulty score: forgetting vs loss trajectory", "",
              "| Budget | Method | Forgetting | Mean loss | Loss variance | Detrended variance |",
              "|---|---|---|---|---|---|"] + rows + [""]

    # ---- smaller extensions
    small = []
    for b, eb in C.EQUAL_BUDGETS.items():
        small.append(f"| Random at equal compute ({eb:.0%} for the {b:.0%} pipeline) | {cell(R, keys(eb, Method('random'), S))} |")
    for b in C.BUDGETS:
        try:
            d = C.choose(R, b)["best_prefilter"]
        except RuntimeError:
            continue
        small.append(f"| {b:.0%} pre-filter {d}, keep 40% | {cell(R, keys(b, Method('prefilter', d), S))} |")
        small.append(f"| {b:.0%} pre-filter {d}, keep 60% | {cell(R, keys(b, Method('prefilter', d, keep=C.KEEP_FINAL), S))} |")
        small.append(f"| {b:.0%} pre-filter {d}, stochastic greedy | {cell(R, keys(b, Method('prefilter', d, solver='stochastic'), S))} |")
        for v in C.SCORE_VARIANTS:
            small.append(f"| {b:.0%} pre-filter {d}, {v}-only score (seed 0) | {cell(R, keys(b, Method('prefilter', d), [0], v))} |")
        try:
            cm = C.choose_mid(R, b)
            for solver in ("dense", "stochastic"):
                meth = Method("combined", "mid", cm["lam"], m=cm["m"], solver=solver)
                small.append(f"| {b:.0%} FL + mid (m={cm['m']:g}), {solver} greedy | {cell(R, keys(b, meth, S))} |")
        except RuntimeError:
            pass
    small = [r for r in small if not r.endswith("| -- |")]
    if small:
        L += ["## Other checks", "", "| Setting | Test accuracy |", "|---|---|"] + small + [""]

    (out / "extra.md").write_text("\n".join(L))
    print(f"wrote {out / 'extra.md'}")


if __name__ == "__main__":
    main()
