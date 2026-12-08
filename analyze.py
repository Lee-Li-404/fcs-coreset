"""Summaries and figures from <work-dir>/results. Safe to run at any point; it uses what exists.

    python analyze.py --work-dir work

Writes to <work-dir>/analysis/:
  choices.json            best lambda / direction per budget (from Phase A validation accuracy)
  phase_a.csv             all Phase A runs
  summary.md              Phase B test accuracy (mean ± std), timing, ablations, keep ratio
  fig1_lambda_sweep.png   validation accuracy vs lambda
  fig2_final.png          Phase B test accuracy with error bars
  fig3_rank_dist.png      forgetting rank of the examples each method selected
  fig4_mid_sweep.png      mid-difficulty bonus: validation accuracy vs target difficulty m (Section 3.3)

summary.md also has, when the runs exist: the full-data reference, the middle-window pre-filter,
the mid-difficulty sweep and final comparison (3.3), re-selection during training (3.4, from
results_dyn/), EL2N vs forgetting (3.5), how much the difficulty scores agree, and the numbers
behind hypotheses H1-H4, the concave-bonus comparison and CRAIG-style weighted training.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fcs import configs as C  # noqa: E402
from fcs.select import PREFILTER_KEEP, Method, forgetting_rank, value_rank  # noqa: E402
from fcs.utils import read_json, write_json_atomic  # noqa: E402

# Validated categorical slots (light surface): blue, orange; neutrals for references.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
DIR_COLOR = {"hard": BLUE, "easy": ORANGE}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def _mid_m(row) -> float:
    v = row.get("m") if hasattr(row, "get") else None
    return 0.5 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def label(row) -> str:
    m = row["method"]
    d = row["direction"]
    if d == "mid":
        d = f"mid m={_mid_m(row):g}"
    if m == "random":
        return "Random"
    if m == "full":
        return "Full data"
    if m == "fl":
        return "FL (λ=0)"
    if m == "topk":
        return f"Top-k {d}"
    if m == "combined":
        return f"FL+λ {d} (λ={row['lam']:g})"
    if m == "prefilter":
        return f"Pre-filter {keep_of(row):.0%} {d}"
    return m


def pm(s: pd.Series, digits: int = 2) -> str:
    """mean ± std (in %) of a series of accuracies; std left out for a single run."""
    if not len(s):
        return ""
    out = f"{100 * s.mean():.{digits}f}"
    return out + (f" ± {100 * s.std(ddof=1):.{digits}f}" if len(s) > 1 else "")


def runs_of(df: pd.DataFrame, budget: float, method: Method, scores: str = "full") -> pd.DataFrame:
    return df[(df["budget"] == budget) & (df["method_key"] == method.key) & (df["scores"] == scores)]


def keep_of(row) -> float:
    k = row.get("keep") if hasattr(row, "get") else None
    return PREFILTER_KEEP if k is None or (isinstance(k, float) and np.isnan(k)) else float(k)


def proxy_minutes(work: Path, tag: str = "") -> float | None:
    """Cost of producing scores + features: proxy training plus feature extraction, in minutes."""
    p = work / "proxy" / (f"proxy_{tag}_meta.json" if tag else "proxy_meta.json")
    if not p.exists():
        return None
    m = read_json(p)
    return (m["train_time_s"] + m.get("feature_time_s", 0.0)) / 60


def cheap_lines(df: pd.DataFrame, work: Path, choices: dict) -> list[str]:
    """Short-proxy ablation: the chosen pre-filter with scores and features from a 60-, 20- or
    10-epoch proxy (test accuracy over seeds, and the proxy's cost)."""
    rows = []
    for b, ch in choices.items():
        b = float(b)
        pf = Method("prefilter", ch["best_prefilter"]).key
        for tag, ep in [("full", 60)] + [(t, C.cheap_epochs(t)) for t in C.CHEAP_TAGS]:
            g = df[(df["budget"] == b) & (df["method_key"] == pf) & (df["scores"] == tag)]
            if len(g):
                rows.append((b, ch["best_prefilter"], ep, g["test_acc"].mean(),
                             g["test_acc"].std(ddof=1) if len(g) > 1 else float("nan"), g["seed"].nunique(),
                             proxy_minutes(work, "" if tag == "full" else tag)))
    if not any(r[2] != 60 for r in rows):
        return []
    lines = ["## Short-proxy ablation (pre-filter in the chosen direction)", "",
             "Scores and features both come from the proxy in each row. Proxy cost = training + feature extraction.", "",
             "| Budget | Direction | Proxy epochs | Test acc (%) | Seeds | Proxy (min) |", "|---|---|---|---|---|---|"]
    for b, d, ep, mean, std, n, pm in rows:
        sd = "" if np.isnan(std) else f" ± {100 * std:.2f}"
        cost = "" if pm is None else f"{pm:.1f}"
        lines.append(f"| {b:.0%} | {d} | {ep} | {100 * mean:.2f}{sd} | {n} | {cost} |")
    lines.append("")
    return lines


def keep_lines(df: pd.DataFrame, choices: dict) -> list[str]:
    """Pre-filter keep ratio sweep (seed 0, validation and test accuracy)."""
    a = df[(df["seed"] == 0) & (df["scores"] == "full") & (df["method"] == "prefilter")].copy()
    if not len(a):
        return []
    a["keep_r"] = a.apply(keep_of, axis=1)
    rows = []
    for b, ch in choices.items():
        g = a[(a["budget"] == float(b)) & (a["direction"] == ch["best_prefilter"])].sort_values("keep_r")
        if g["keep_r"].nunique() > 1:
            rows.append((float(b), g))
    if not rows:
        return []
    lines = ["## Pre-filter keep ratio (seed 0)", "",
             "| Budget | Direction | Keep | Val acc (%) | Test acc (%) | Selection (s) |", "|---|---|---|---|---|---|"]
    for b, g in rows:
        best = g["val_acc"].idxmax()
        for i, r in g.iterrows():
            k = f"**{r['keep_r']:.0%}**" if i == best else f"{r['keep_r']:.0%}"
            lines.append(f"| {b:.0%} | {r['direction']} | {k} | {100 * r['val_acc']:.2f} | "
                         f"{100 * r['test_acc']:.2f} | {r['select_time_s']:.1f} |")
    lines += ["", "Bold: best keep ratio by validation accuracy.", ""]
    return lines


def window_lines(df: pd.DataFrame, choices: dict) -> list[str]:
    """Middle-window pre-filter vs the easy and hard pre-filters (seed 0)."""
    w = Method("prefilter", "mid", m=C.WINDOW_M)
    if not len(df[(df["method_key"] == w.key) & (df["scores"] == "full")]):
        return []
    lines = ["## Middle-window pre-filter (seed 0)", "",
             f"Candidates: the 40% of each class whose rank is closest to {C.WINDOW_M:g}, then FL greedy.", "",
             "| Budget | Pre-filter | Val acc (%) | Test acc (%) |", "|---|---|---|---|"]
    for b in C.BUDGETS:
        for meth, name in [(Method("prefilter", "easy"), "easy 40%"), (Method("prefilter", "hard"), "hard 40%"),
                           (w, "middle 40%")]:
            g = runs_of(df, b, meth)
            g = g[g["seed"] == 0]
            if len(g):
                lines.append(f"| {b:.0%} | {name} | {100 * g['val_acc'].iloc[0]:.2f} | {100 * g['test_acc'].iloc[0]:.2f} |")
    lines.append("")
    return lines


def mid_choices(results: dict) -> dict:
    out = {}
    for b in C.BUDGETS:
        try:
            out[f"{b:g}"] = C.choose_mid(results, b)
        except RuntimeError:
            pass
    return out


def mid_lines(df: pd.DataFrame, choices: dict, mid_ch: dict) -> list[str]:
    """Section 3.3: the (m, λ) sweep, then the best setting against its parts and the Phase B methods."""
    sw = df[(df["method"] == "combined") & (df["direction"] == "mid") & (df["seed"] == 0) & (df["scores"] == "full")]
    if not len(sw):
        return []
    lines = ["## Mid-difficulty bonus, sweep (Section 3.3, seed 0)", "",
             "Bonus 1 − |rank − m|. Bold: best (m, λ) per budget by validation accuracy.", "",
             "| Budget | m | λ | Val acc (%) | Test acc (%) |", "|---|---|---|---|---|"]
    for b, g in sw.groupby("budget"):
        best = g["val_acc"].idxmax()
        for i, r in g.sort_values(["m", "lam"]).iterrows():
            v = f"**{100 * r['val_acc']:.2f}**" if i == best else f"{100 * r['val_acc']:.2f}"
            lines.append(f"| {b:.0%} | {r['m']:g} | {r['lam']:g} | {v} | {100 * r['test_acc']:.2f} |")
    lines.append("")
    rows = []
    for b, cm in mid_ch.items():
        b = float(b)
        cand = [(Method("combined", "mid", cm["lam"], m=cm["m"]), "FL+λ mid (best m, λ)"),
                (Method("topk", "mid", m=cm["m"]), "Top-k mid (difficulty only)"),
                (Method("fl"), "FL (coverage only)"), (Method("random"), "Random")]
        ch = choices.get(f"{b:g}")
        if ch:
            cand += [(Method("combined", d, ch["best_lambda"][d]), f"FL+λ {d} (Phase B)") for d in C.DIRECTIONS]
        for meth, name in cand:
            g = runs_of(df, b, meth)
            if len(g):
                rows.append(f"| {b:.0%} | {name} | {label(g.iloc[0])} | {pm(g['test_acc'])} | {g['seed'].nunique()} |")
    if rows:
        lines += ["## Mid-difficulty bonus, final (Section 3.3)", "",
                  "| Budget | Role | Method | Test acc (%) | Seeds |", "|---|---|---|---|---|"] + rows + [""]
    return lines


def el2n_lines(df: pd.DataFrame, mid_ch: dict) -> list[str]:
    """Section 3.5: the same methods with forgetting ranks vs EL2N ranks."""
    e = df[df["scores"] == "el2n"]
    if not len(e):
        return []
    lines = ["## EL2N instead of forgetting (Section 3.5)", "",
             "Only the difficulty score changes; features are the 60-epoch proxy's in both columns.", "",
             "| Budget | Method | Forgetting: test acc (%) | Seeds | EL2N: test acc (%) | Seeds |",
             "|---|---|---|---|---|---|"]
    for (b, mk), g in e.groupby(["budget", "method_key"]):
        f_ = df[(df["budget"] == b) & (df["method_key"] == mk) & (df["scores"] == "full")]
        f_ = f_[f_["seed"].isin(g["seed"].unique())]
        lines.append(f"| {b:.0%} | {g['label'].iloc[0]} | {pm(f_['test_acc'])} | {f_['seed'].nunique()} | "
                     f"{pm(g['test_acc'])} | {g['seed'].nunique()} |")
    lines.append("")
    return lines


def score_agreement_lines(work: Path) -> list[str]:
    """How similar the difficulty rankings are: within-class Spearman correlation with the 60-epoch
    forgetting rank, and the share of its hardest / easiest 10% that the other score also puts there."""
    p = work / "proxy" / "proxy.npz"
    if not p.exists():
        return []
    z = np.load(p)
    labels = z["labels"]
    ranks = {"Forgetting, 60-epoch proxy": forgetting_rank(labels, z["forgets_full"], z["never_full"], z["loss_full"]),
             "Forgetting, first 10 epochs of that proxy": forgetting_rank(labels, z["forgets_early"], z["never_early"], z["loss_early"])}
    for t in C.CHEAP_TAGS:
        pc = work / "proxy" / f"proxy_{t}.npz"
        if pc.exists():
            zc = np.load(pc)
            ranks[f"Forgetting, separate {C.cheap_epochs(t)}-epoch proxy"] = forgetting_rank(
                zc["labels"], zc["forgets_full"], zc["never_full"], zc["loss_full"])
    pe = work / "proxy" / "el2n.npz"
    if pe.exists():
        ranks["EL2N"] = value_rank(labels, np.load(pe)["el2n"])
    if len(ranks) < 2:
        return []
    names = list(ranks)
    ref = ranks[names[0]]
    lines = ["## Agreement between difficulty scores", "",
             f"Compared with: {names[0]}. Spearman is computed inside each class and averaged.", "",
             "| Score | Spearman | Hardest 10% shared | Easiest 10% shared |", "|---|---|---|---|"]
    for n in names[1:]:
        r = ranks[n]
        rho = np.mean([np.corrcoef(ref[labels == c], r[labels == c])[0, 1] for c in np.unique(labels)])
        hard = ((ref >= 0.9) & (r >= 0.9)).sum() / max(1, (ref >= 0.9).sum())
        easy = ((ref <= 0.1) & (r <= 0.1)).sum() / max(1, (ref <= 0.1).sum())
        lines.append(f"| {n} | {rho:.2f} | {hard:.0%} | {easy:.0%} |")
    lines.append("")
    return lines


def dynamic_lines(work: Path, df: pd.DataFrame, choices: dict) -> list[str]:
    """Section 3.4: re-selection during training, with the fixed-subset references at the same budget."""
    d_dir = work / "results_dyn"
    recs = [read_json(p) for p in sorted(d_dir.glob("*.json"))] if d_dir.exists() else []
    if not recs:
        return []
    dd = pd.DataFrame(recs)
    names = {"dyn_random": "Dynamic random", "dyn_mid": "Dynamic FL+λ mid (m rising)", "dyn_fl": "Dynamic FL (λ=0)"}
    lines = ["## Re-selection during training (Section 3.4)", "",
             "Same number of SGD steps as a fixed subset. 'Distinct' = share of the pool used at least once.", "",
             "| Budget | Method | Re-select every | Test acc (%) | Seeds | Distinct | Selection (s) |",
             "|---|---|---|---|---|---|---|"]
    for (b, m, r), g in dd.groupby(["budget", "method", "reselect_every"]):
        lines.append(f"| {b:.0%} | {names.get(m, m)} | {r} epochs | {pm(g['test_acc'])} | {g['seed'].nunique()} | "
                     f"{g['distinct_frac'].mean():.0%} | {g['select_time_s'].mean():.0f} |")
    for b in sorted(dd["budget"].unique()):
        refs = [(Method("random"), "Fixed random")]
        ch = choices.get(f"{b:g}")
        if ch:
            d = ch["best_direction"]
            refs.append((Method("combined", d, ch["best_lambda"][d]), f"Fixed FL+λ {d}"))
        for meth, name in refs:
            g = runs_of(df, b, meth)
            if len(g):
                lines.append(f"| {b:.0%} | {name} | never | {pm(g['test_acc'])} | {g['seed'].nunique()} | {b:.0%} | "
                             f"{g['select_time_s'].mean():.0f} |")
    lines.append("")
    return lines


def hypothesis_lines(df: pd.DataFrame, choices: dict, mid_ch: dict) -> list[str]:
    """The numbers behind H1-H4 (test accuracy, mean over seeds). No verdicts: with three seeds, a
    difference smaller than about one standard deviation is not evidence either way."""
    if not choices:
        return []

    def acc(b, meth):
        g = runs_of(df, b, meth)
        return g["test_acc"] if g["seed"].nunique() > 1 else pd.Series(dtype=float)

    lines = ["## Numbers behind the hypotheses", "",
             "Test accuracy (%), mean ± std over seeds; Δ in percentage points. Read Δ against the stds.", ""]
    for b, ch in choices.items():
        b = float(b)
        comb = {d: acc(b, Method("combined", d, ch["best_lambda"][d])) for d in C.DIRECTIONS}
        if not all(len(v) for v in comb.values()):
            continue
        fl, rnd = acc(b, Method("fl")), acc(b, Method("random"))
        topk = {d: acc(b, Method("topk", d)) for d in C.DIRECTIONS}
        bd = ch["best_direction"]  # chosen on validation data in Phase A, not on these test numbers
        bt = max(C.DIRECTIONS, key=lambda d: topk[d].mean() if len(topk[d]) else -1)
        lines.append(f"**Budget {b:.0%}**")
        lines.append("")
        if len(fl) and len(topk[bt]):
            lines.append(f"- H1 (combined beats both parts): FL+λ {bd} {pm(comb[bd])}; FL {pm(fl)} "
                         f"(Δ {100 * (comb[bd].mean() - fl.mean()):+.2f}); better top-k on test ({bt}) {pm(topk[bt])} "
                         f"(Δ {100 * (comb[bd].mean() - topk[bt].mean()):+.2f})"
                         + (f"; random {pm(rnd)} (Δ {100 * (comb[bd].mean() - rnd.mean()):+.2f})" if len(rnd) else ""))
        lines.append(f"- H2 (direction): FL+λ easy {pm(comb['easy'])}, FL+λ hard {pm(comb['hard'])} "
                     f"(easy − hard = {100 * (comb['easy'].mean() - comb['hard'].mean()):+.2f})")
        pf = runs_of(df, b, Method("prefilter", ch["best_prefilter"]))
        flr = runs_of(df, b, Method("fl"))
        if pf["seed"].nunique() > 1 and len(flr):
            lines.append(f"- H3 (pre-filter): pre-filter {ch['best_prefilter']} {pm(pf['test_acc'])} "
                         f"(Δ vs FL+λ {bd} {100 * (pf['test_acc'].mean() - comb[bd].mean()):+.2f}); selection "
                         f"{pf['select_time_s'].mean():.1f}s vs {flr['select_time_s'].mean():.1f}s for FL "
                         f"({flr['select_time_s'].mean() / max(pf['select_time_s'].mean(), 1e-9):.1f}× faster)")
        cm = mid_ch.get(f"{b:g}")
        if cm:
            mid = acc(b, Method("combined", "mid", cm["lam"], m=cm["m"]))
            if len(mid):
                lines.append(f"- H4 (mid difficulty): FL+λ mid (m={cm['m']:g}, λ={cm['lam']:g}) {pm(mid)} "
                             f"(Δ vs FL+λ {bd} {100 * (mid.mean() - comb[bd].mean()):+.2f})")
        lines.append("")
    return lines if len(lines) > 4 else []


def concave_lines(df: pd.DataFrame, df_sqrt: pd.DataFrame, choices: dict) -> list[str]:
    """Bonus shape: modular (λ · mean bonus) vs concave (λ · sqrt(mean bonus)), same λ, seed 0."""
    if not len(df_sqrt):
        return []
    lines = ["## Bonus shape: modular vs concave (seed 0)", "",
             "Same direction and λ; only the shape of the difficulty term changes.", "",
             "| Budget | Direction | λ | Modular: val / test (%) | Concave: val / test (%) |", "|---|---|---|---|---|"]
    for (b, d), g in df_sqrt[df_sqrt["seed"] == 0].groupby(["budget", "direction"]):
        for _, r in g.sort_values("lam").iterrows():
            mod = runs_of(df, b, Method("combined", d, r["lam"]))
            mod = mod[mod["seed"] == 0]
            mtxt = f"{100 * mod['val_acc'].iloc[0]:.2f} / {100 * mod['test_acc'].iloc[0]:.2f}" if len(mod) else ""
            lines.append(f"| {b:.0%} | {d} | {r['lam']:g} | {mtxt} | {100 * r['val_acc']:.2f} / {100 * r['test_acc']:.2f} |")
    lines.append("")
    return lines


def weights_lines(df: pd.DataFrame, df_w: pd.DataFrame) -> list[str]:
    """CRAIG-style weights: the same subsets trained with and without coverage weights on the loss."""
    if not len(df_w):
        return []
    lines = ["## Weighted training (CRAIG-style coverage weights)", "",
             "Same subsets and seeds; with weights, each selected example's loss is multiplied by the number "
             "of pool examples it represents (scaled to mean 1).", "",
             "| Budget | Method | Unweighted: test acc (%) | Weighted: test acc (%) | Seeds |", "|---|---|---|---|---|"]
    for (b, mk), g in df_w.groupby(["budget", "method_key"]):
        u = df[(df["budget"] == b) & (df["method_key"] == mk) & (df["scores"] == "full")]
        u = u[u["seed"].isin(g["seed"].unique())]
        lines.append(f"| {b:.0%} | {g['label'].iloc[0]} | {pm(u['test_acc'])} | {pm(g['test_acc'])} | {g['seed'].nunique()} |")
    lines.append("")
    return lines


def fig_mid_sweep(df: pd.DataFrame, choices: dict, out: Path) -> bool:
    sw = df[(df["method"] == "combined") & (df["direction"] == "mid") & (df["seed"] == 0) & (df["scores"] == "full")]
    if not len(sw):
        return False
    budgets = sorted(sw["budget"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.2 * len(budgets), 3.8), squeeze=False)
    lams = sorted(sw["lam"].unique())
    styles = ["-o", "--s", ":^", "-.d"]
    for ax, b in zip(axes[0], budgets):
        g = sw[sw["budget"] == b]
        for i, lam in enumerate(lams):
            c = g[g["lam"] == lam].sort_values("m")
            ax.plot(c["m"], 100 * c["val_acc"], styles[i % len(styles)], color=INK, lw=2, ms=6,
                    label=f"FL + λ·mid, λ={lam:g}")
        ch = choices.get(f"{b:g}")
        if ch:
            for d in C.DIRECTIONS:
                r = runs_of(df, b, Method("combined", d, ch["best_lambda"][d]))
                r = r[r["seed"] == 0]
                if len(r):
                    ax.axhline(100 * r["val_acc"].iloc[0], color=DIR_COLOR[d], lw=1.5, ls="--",
                               label=f"FL + λ·{d} (best λ)")
        r = runs_of(df, b, Method("fl"))
        r = r[r["seed"] == 0]
        if len(r):
            ax.axhline(100 * r["val_acc"].iloc[0], color=MUTED, lw=1.2, label="FL (λ=0)")
        ax.set_xticks(sorted(g["m"].unique()))
        ax.set_xlabel("Target difficulty m (0 = easiest, 1 = hardest)")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_title(f"Budget {b:.0%}", color=INK, loc="left")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_lambda_sweep(a: pd.DataFrame, out: Path):
    budgets = sorted(a["budget"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.2 * len(budgets), 3.8), squeeze=False)
    for ax, b in zip(axes[0], budgets):
        d = a[a["budget"] == b]
        for direction in C.DIRECTIONS:
            c = d[(d["method"] == "combined") & (d["direction"] == direction)].sort_values("lam")
            if len(c):
                ax.plot(c["lam"], 100 * c["val_acc"], "-o", color=DIR_COLOR[direction], lw=2, ms=6,
                        label=f"FL + λ·score ({direction})")
            t = d[(d["method"] == "topk") & (d["direction"] == direction)]
            if len(t):
                ax.axhline(100 * t["val_acc"].iloc[0], color=DIR_COLOR[direction], lw=1.2, ls=":",
                           label=f"Top-k {direction}")
        for m, ls, name in [("fl", "-", "FL (λ=0)"), ("random", "--", "Random")]:
            r = d[d["method"] == m]
            if len(r):
                ax.axhline(100 * r["val_acc"].iloc[0], color=MUTED, lw=1.2, ls=ls, label=name)
        ax.set_xscale("log")
        ax.set_xticks(list(C.LAMBDAS))
        ax.set_xticklabels([f"{x:g}" for x in C.LAMBDAS])
        ax.set_xlabel("λ (weight of forgetting term)")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_title(f"Budget {b:.0%}", color=INK, loc="left")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_final(g: pd.DataFrame, out: Path):
    budgets = sorted(g["budget"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.2 * len(budgets), 0.45 * g.groupby("budget").size().max() + 1.4),
                             squeeze=False)
    for ax, b in zip(axes[0], budgets):
        d = g[g["budget"] == b].sort_values("mean")
        y = np.arange(len(d))
        colors = [DIR_COLOR.get(r["direction"], MUTED) if r["method"] == "combined" else "#9a998f"
                  for _, r in d.iterrows()]
        ax.barh(y, 100 * d["mean"], xerr=100 * d["std"].fillna(0), color=colors, height=0.6,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        ax.set_yticks(y)
        ax.set_yticklabels(d["label"])
        lo = 100 * (d["mean"] - d["std"].fillna(0)).min()
        hi = 100 * (d["mean"] + d["std"].fillna(0)).max()
        pad = max(0.5, 0.15 * (hi - lo))
        ax.set_xlim(lo - pad, hi + pad)
        for yi, (_, r) in zip(y, d.iterrows()):
            ax.text(100 * (r["mean"] + (0 if np.isnan(r["std"]) else r["std"])) + pad * 0.1, yi,
                    f"{100 * r['mean']:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlabel("Test accuracy (%), mean ± std over seeds")
        ax.set_title(f"Budget {b:.0%}", color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_rank_dist(work: Path, keys: list[tuple[str, str]], out: Path):
    z = np.load(work / "proxy" / "proxy.npz")
    rank = forgetting_rank(z["labels"], z["forgets_full"], z["never_full"], z["loss_full"])
    data, names = [], []
    for subset_key, name in keys:
        p = work / "subsets" / f"{subset_key}.npz"
        if p.exists():
            data.append(rank[np.load(p)["pos"]])
            names.append(name)
    if not data:
        return False
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(data) + 1.2))
    # Matplotlib >= 3.10 uses `orientation`; older versions (e.g. some Colab images) use `vert`.
    mpl_ver = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    horiz = {"orientation": "horizontal"} if mpl_ver >= (3, 10) else {"vert": False}
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, **horiz)
    for patch in bp["boxes"]:
        patch.set(facecolor="#cde2fb", edgecolor=BLUE)
    ax.set_yticks(range(1, len(names) + 1))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Forgetting rank of selected examples (0 = easiest, 1 = hardest)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    work = Path(args.work_dir)
    C.use_grid(work)
    out = work / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    results = C.load_results(work / "results")
    if not results:
        raise SystemExit("No results yet.")
    df = pd.DataFrame(results.values())
    for col in ("m", "keep"):  # absent in results written before these fields existed
        if col not in df:
            df[col] = np.nan
    for col, default in (("shape", "modular"), ("weighted", False)):
        df[col] = df[col].fillna(default) if col in df else default
    df["label"] = df.apply(label, axis=1)
    # The concave-bonus and weighted-loss runs are variants of existing methods: keep them out of
    # every other table and figure, and report them in their own sections.
    df_sqrt = df[df["shape"] == "sqrt"]
    df_w = df[df["weighted"].astype(bool)]
    df = df[(df["shape"] == "modular") & ~df["weighted"].astype(bool)]
    lines = ["# Results summary", ""]

    meta_p = work / "proxy" / "proxy_meta.json"
    if meta_p.exists():
        meta = read_json(meta_p)
        lines += [f"Proxy run ({meta['epochs']} epochs on all {meta['pool_size']} pool images): "
                  f"val {100 * meta['val_acc']:.2f}%, test {100 * meta['test_acc']:.2f}%, "
                  f"{meta['train_time_s'] / 60:.1f} min on {meta['device']}.", ""]
    full = df[df["method"] == "full"]
    if len(full):
        r = full.iloc[0]
        lines += [f"Full-data reference (same {int(r['epochs'])}-epoch recipe on all {int(r['n_selected'])} pool images): "
                  f"val {100 * r['val_acc']:.2f}%, test {100 * r['test_acc']:.2f}%, "
                  f"{r['train_time_s'] / 60:.1f} min.", ""]

    # Phase A: seed 0, full scores, main budgets, default keep ratio (the keep sweep is separate)
    a = df[(df["seed"] == 0) & (df["scores"] == "full") & (df["budget"].isin(C.BUDGETS))
           & (df["direction"] != "mid")]
    if "keep" in a:
        a = a[a.apply(keep_of, axis=1) == PREFILTER_KEEP]
    a.sort_values(["budget", "method", "direction", "lam"]).to_csv(out / "phase_a.csv", index=False)
    fig_lambda_sweep(a, out / "fig1_lambda_sweep.png")

    choices = {}
    for b in C.BUDGETS:
        try:
            choices[f"{b:g}"] = C.choose(results, b)
        except RuntimeError as e:
            lines.append(f"- Budget {b:.0%}: Phase A incomplete ({e})")
    write_json_atomic(out / "choices.json", choices)
    if choices:
        lines += ["## Choices from Phase A (validation accuracy)", ""]
        for b, ch in choices.items():
            lines.append(f"- Budget {float(b):.0%}: λ hard = {ch['best_lambda']['hard']:g}, "
                         f"λ easy = {ch['best_lambda']['easy']:g}, pre-filter = {ch['best_prefilter']}, "
                         f"best direction = {ch['best_direction']}")
        lines.append("")

    # Phase B: methods chosen per budget, all seeds, full scores
    rows = []
    for b, ch in choices.items():
        keys = {m.key for m in C.phase_b_methods(ch)}
        rows.append(df[(df["budget"] == float(b)) & (df["scores"] == "full") & (df["method_key"].isin(keys))])
    if rows:
        b_df = pd.concat(rows)
        g = (b_df.groupby(["budget", "method", "direction", "lam", "label"], as_index=False)
             .agg(mean=("test_acc", "mean"), std=("test_acc", "std"), seeds=("seed", "nunique"),
                  select_s=("select_time_s", "mean"), train_min=("train_time_s", lambda s: s.mean() / 60)))
        fig_final(g, out / "fig2_final.png")
        lines += ["## Test accuracy (Phase B)", "",
                  "| Budget | Method | Test acc (%) | Seeds | Selection (s) | Train (min) |",
                  "|---|---|---|---|---|---|"]
        for _, r in g.sort_values(["budget", "mean"], ascending=[True, False]).iterrows():
            std = "" if np.isnan(r["std"]) else f" ± {100 * r['std']:.2f}"
            lines.append(f"| {r['budget']:.0%} | {r['label']} | {100 * r['mean']:.2f}{std} | {r['seeds']} | "
                         f"{r['select_s']:.1f} | {r['train_min']:.1f} |")
        lines.append("")

        rank_keys = []
        for b, ch in choices.items():
            for m in C.phase_b_methods(ch):
                rc = C.RunConfig(float(b), m, 0)
                rank_keys.append((rc.subset_key, f"{float(b):.0%} · {label({'method': m.name, 'direction': m.direction, 'lam': m.lam})}"))
        fig_rank_dist(work, rank_keys, out / "fig3_rank_dist.png")

    # Ablation: early scores vs full scores for the same method
    ab = df[df["scores"] == "early"]
    if len(ab):
        lines += ["## Early-score ablation", "", "| Budget | Method | Scores | Test acc (%) | Seeds |",
                  "|---|---|---|---|---|"]
        for (b, mk), grp in ab.groupby(["budget", "method_key"]):
            full = df[(df["budget"] == b) & (df["method_key"] == mk) & (df["scores"] == "full")]
            for name, d in [("full", full), ("early", grp)]:
                if len(d):
                    lines.append(f"| {b:.0%} | {d['label'].iloc[0]} | {name} | "
                                 f"{100 * d['test_acc'].mean():.2f} ± {100 * d['test_acc'].std(ddof=1) if len(d) > 1 else 0:.2f} | "
                                 f"{d['seed'].nunique()} |")
        lines.append("")

    lines += cheap_lines(df, work, choices)
    lines += keep_lines(df, choices)
    lines += window_lines(df, choices)
    mid_ch = mid_choices(results)
    if mid_ch:
        write_json_atomic(out / "choices_mid.json", mid_ch)
    lines += mid_lines(df, choices, mid_ch)
    fig_mid_sweep(df, choices, out / "fig4_mid_sweep.png")
    lines += dynamic_lines(work, df, choices)
    lines += el2n_lines(df, mid_ch)
    lines += score_agreement_lines(work)
    lines += concave_lines(df, df_sqrt, choices)
    lines += weights_lines(df, df_w)
    lines += hypothesis_lines(df, choices, mid_ch)

    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
