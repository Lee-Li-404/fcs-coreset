"""LaTeX tables for the report, from <work-dir>/results. Run after analyze.py:

    python report_tables.py --work-dir work

Writes <work-dir>/analysis/tables.tex, which defines one command per table (\\TableMain,
\\TableCheap, \\TableScores, \\TableDynamic, \\TableVariants). Copy tables.tex and the fig*.png files
next to report.tex; the report uses whichever tables exist and shows a placeholder for the rest.
Cells of methods that have not been run are left as "--".
"""
import argparse
from pathlib import Path

import pandas as pd

from fcs import configs as C
from fcs.select import Method
from fcs.utils import read_json


def cell(s: pd.Series) -> str:
    if not len(s):
        return "--"
    out = f"{100 * s.mean():.2f}"
    return out + (f" $\\pm$ {100 * s.std(ddof=1):.2f}" if len(s) > 1 else "")


def runs(df, budget, method, scores="full", weighted=False):
    g = df[(df["budget"] == budget) & (df["method_key"] == method.key) & (df["scores"] == scores)]
    return g[g["weighted"].astype(bool) == weighted]["test_acc"]


def tabular(header: list[str], rows: list[list[str]], align: str) -> str:
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    return ("\\begin{tabular}{" + align + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
            + body + " \\\\\n\\bottomrule\n\\end{tabular}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    work = Path(args.work_dir)
    C.use_grid(work)
    results = C.load_results(work / "results")
    if not results:
        raise SystemExit("No results yet.")
    df = pd.DataFrame(results.values())
    for col, default in (("weighted", False), ("shape", "modular")):
        df[col] = df[col].fillna(default) if col in df else default
    budgets = [b for b in C.BUDGETS]
    bh = [f"{b:.0%}".replace("%", "\\%") for b in budgets]
    choices, mid = {}, {}
    for b in budgets:
        try:
            choices[b] = C.choose(results, b)
        except RuntimeError:
            pass
        try:
            mid[b] = C.choose_mid(results, b)
        except RuntimeError:
            pass
    cmds = {}

    # ---- main table: one row per method, one column per budget
    def per_budget(fn):  # fn(budget) -> (Method or None)
        out = []
        for b in budgets:
            m = fn(b)
            out.append(cell(runs(df, b, m)) if m is not None else "--")
        return out

    def note(fn):  # the per-budget setting, e.g. the chosen lambda, for the method column
        vals = [fn(b) for b in budgets if b in choices or b in mid]
        return ", ".join(v for v in vals if v)

    rows = [["Random"] + per_budget(lambda b: Method("random")),
            ["FL (coverage only)"] + per_budget(lambda b: Method("fl")),
            ["Top-$k$ easy"] + per_budget(lambda b: Method("topk", "easy")),
            ["Top-$k$ hard"] + per_budget(lambda b: Method("topk", "hard"))]
    for d in C.DIRECTIONS:
        lam = note(lambda b, d=d: f"{choices[b]['best_lambda'][d]:g}" if b in choices else "")
        rows.append([f"FL + $\\lambda\\cdot${d} ($\\lambda$ = {lam})"]
                    + per_budget(lambda b, d=d: Method("combined", d, choices[b]["best_lambda"][d]) if b in choices else None))
    pf = note(lambda b: choices[b]["best_prefilter"] if b in choices else "")
    rows.append([f"Pre-filter 40\\% ({pf})"]
                + per_budget(lambda b: Method("prefilter", choices[b]["best_prefilter"]) if b in choices else None))
    if mid:
        ms = note(lambda b: f"$m$ = {mid[b]['m']:g}" if b in mid else "")
        rows.append([f"FL + $\\lambda\\cdot$mid ({ms})"]
                    + per_budget(lambda b: Method("combined", "mid", mid[b]["lam"], m=mid[b]["m"]) if b in mid else None))
        rows.append([f"Top-$k$ mid ({ms})"] + per_budget(lambda b: Method("topk", "mid", m=mid[b]["m"]) if b in mid else None))
    full = df[df["method"] == "full"]["test_acc"]
    rows.append(["Full data (100\\%)"] + [f"\\multicolumn{{{len(budgets)}}}{{c}}{{{cell(full)}}}"])
    cmds["TableMain"] = tabular(["Method"] + bh, rows, "l" + "c" * len(budgets))

    # ---- how cheap can the scores be: pre-filter with full / early / short proxies / EL2N
    rows = []
    def minutes(tag):
        p = work / "proxy" / (f"proxy_{tag}_meta.json" if tag else "proxy_meta.json")
        if not p.exists():
            return "--"
        m = read_json(p)
        return f"{(m['train_time_s'] + m.get('feature_time_s', 0.0)) / 60:.1f}"
    def el2n_minutes():
        p = work / "proxy" / "el2n_meta.json"
        if not p.exists():
            return "--"
        m = read_json(p)
        return f"{(m['train_time_s'] + m['score_time_s']) / 60:.1f}"
    for name, scores, cost in [("Forgetting, 60-epoch proxy", "full", minutes("")),
                               ("Forgetting, 20-epoch proxy", "e20", minutes("e20")),
                               ("Forgetting, 10-epoch proxy", "e10", minutes("e10")),
                               ("EL2N (features: 60-epoch proxy)", "el2n", el2n_minutes())]:
        r = [name, cost]
        for b in budgets:
            r.append(cell(runs(df, b, Method("prefilter", choices[b]["best_prefilter"]), scores)) if b in choices else "--")
        rows.append(r)
    if any(c != "--" for r in rows[1:] for c in r[2:]):
        cmds["TableCheap"] = tabular(["Scores (pre-filter, chosen direction)", "Cost (min)"] + bh, rows,
                                     "lc" + "c" * len(budgets))

    # ---- EL2N vs forgetting, both pre-filter directions
    rows = []
    for d in C.DIRECTIONS:
        for name, scores in (("forgetting", "full"), ("EL2N", "el2n")):
            r = [f"Pre-filter {d}, {name}"]
            for b in budgets:
                e = df[(df["budget"] == b) & (df["method_key"] == Method("prefilter", d).key) & (df["scores"] == "el2n")]
                seeds = e["seed"].unique()
                g = df[(df["budget"] == b) & (df["method_key"] == Method("prefilter", d).key)
                       & (df["scores"] == scores) & (df["seed"].isin(seeds)) & ~df["weighted"].astype(bool)]
                r.append(cell(g["test_acc"]))
            rows.append(r)
    if any(c != "--" for r in rows for c in r[1:]):
        cmds["TableScores"] = tabular(["Method, score"] + bh, rows, "l" + "c" * len(budgets))

    # ---- re-selection during training
    d_dir = work / "results_dyn"
    recs = [read_json(p) for p in sorted(d_dir.glob("*.json"))] if d_dir.exists() else []
    if recs:
        dd = pd.DataFrame(recs)
        names = {"dyn_random": "Dynamic random", "dyn_mid": "Dynamic FL + $\\lambda\\cdot$mid ($m$ rising)",
                 "dyn_fl": "Dynamic FL"}
        rows = []
        for (b, m, r), g in dd.groupby(["budget", "method", "reselect_every"]):
            rows.append([names.get(m, m), f"{b:.0%}".replace("%", "\\%"), f"every {r} epochs", cell(g["test_acc"]),
                         f"{100 * g['distinct_frac'].mean():.0f}\\%"])
        for b in sorted(dd["budget"].unique()):
            rows.append(["Fixed random", f"{b:.0%}".replace("%", "\\%"), "never", cell(runs(df, b, Method("random"))),
                         f"{100 * b:.0f}\\%"])
        cmds["TableDynamic"] = tabular(["Method", "Budget", "Re-selection", "Test acc (\\%)", "Distinct used"], rows, "lcccc")

    # ---- variants of the chosen FL + lambda subset: weighted loss, concave bonus
    rows = []
    for b in budgets:
        if b not in choices:
            continue
        d = choices[b]["best_direction"]
        lam = choices[b]["best_lambda"][d]
        bname = f"{b:.0%}".replace("%", "\\%")
        w = runs(df, b, Method("combined", d, lam), weighted=True)
        if len(w):
            seeds = df[(df["budget"] == b) & (df["method_key"] == Method("combined", d, lam).key)
                       & df["weighted"].astype(bool)]["seed"].unique()
            u = df[(df["budget"] == b) & (df["method_key"] == Method("combined", d, lam).key) & (df["scores"] == "full")
                   & ~df["weighted"].astype(bool) & df["seed"].isin(seeds)]["test_acc"]
            rows.append([bname, f"FL + $\\lambda\\cdot${d}: unweighted / weighted loss", f"{cell(u)} / {cell(w)}"])
        fw = runs(df, b, Method("fl"), weighted=True)
        if len(fw):
            rows.append([bname, "FL: unweighted / weighted loss", f"{cell(runs(df, b, Method('fl')))} / {cell(fw)}"])
        cm = df[(df["budget"] == b) & (df["method_key"] == Method("combined", d, lam).key) & (df["seed"] == 0)
                & (df["scores"] == "full") & ~df["weighted"].astype(bool)]["test_acc"]
        cs = runs(df, b, Method("combined", d, lam, shape="sqrt"))
        if len(cs):
            rows.append([bname, f"FL + $\\lambda\\cdot${d}, seed 0: modular / concave bonus", f"{cell(cm)} / {cell(cs)}"])
    if rows:
        cmds["TableVariants"] = tabular(["Budget", "Comparison", "Test acc (\\%)"], rows, "llc")

    out = work / "analysis" / "tables.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "% Generated by report_tables.py from the results folder. Do not edit by hand.\n"
    for name, tab in cmds.items():
        text += f"\\newcommand{{\\{name}}}{{%\n{tab}}}\n"
    out.write_text(text)
    print(f"wrote {out} with {', '.join(cmds)}")


if __name__ == "__main__":
    main()
