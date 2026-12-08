"""Experiment grid. Sections 3.1-3.2 of the proposal: Phase A (sweep), Phase B (final, 3 seeds),
the early-score ablation, the short-proxy ablation (10 / 20 epochs), the pre-filter keep ratio and
the middle-window pre-filter. Extensions: full-data reference, mid-difficulty bonus (3.3) and
EL2N scores (3.5). Re-selection during training (3.4) has its own script, dynamic.py.

Added for the merged repo (see the end of this file): equal-compute random, keep-60% pre-filter
with all seeds, count-only / loss-only scores, stochastic greedy, the budget sweep (2%-50%, best
target difficulty per budget) and loss-trajectory scores (mean loss, loss variance, detrended
variance)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .select import PREFILTER_KEEP, Method
from .utils import read_json

BUDGETS = (0.1, 0.3)
# Starting guess. Before Phase A, run `calibrate_lambda.py --save` on the real proxy: it writes
# <work-dir>/lambdas.json, and every script then uses that grid (see use_grid). The saved grid's
# subsets should span from "mostly FL" to "mostly top-k" (overlap with top-k roughly 30% -> 90%).
LAMBDAS = (0.01, 0.03, 0.1, 0.3)
DIRECTIONS = ("hard", "easy")
SEEDS = (0, 1, 2)
# Pre-filter keep ratio sweep (fraction of each class kept as candidates). 0.4 is the default used
# in Phases A/B; ratios not above the budget are skipped (they would equal top-k).
KEEP_RATIOS = (0.2, 0.4, 0.6, 0.8)
# Scores and features from separate, short proxy runs (proxy.py --epochs N --tag eN), N = 10 and 20.
CHEAP_TAGS = ("e10", "e20")
# Mid-difficulty bonus 1 - |rank - m| (Section 3.3): target difficulties swept in phase "mid".
MID_TARGETS = (0.25, 0.5, 0.75)
# Middle-window pre-filter (Section 4.2): candidates are the 40% of each class closest to this rank.
WINDOW_M = 0.5
# Score types that come from extra files, and the features they are paired with.
#   e10 / e20: scores AND features from a short proxy.   el2n: EL2N scores, features of the main proxy.
EXTRA_SCORES = CHEAP_TAGS + ("el2n",)


def cheap_epochs(tag: str) -> int:
    return int(tag[1:])


def use_grid(work_dir) -> tuple[tuple[float, ...], str]:
    """Use <work-dir>/lambdas.json as the λ grid if it exists, so every machine sharing the work
    folder runs the same grid. Returns (grid, source)."""
    global LAMBDAS
    p = Path(work_dir) / "lambdas.json"
    if p.exists():
        LAMBDAS = tuple(float(x) for x in read_json(p)["lambdas"])
        return LAMBDAS, str(p)
    return LAMBDAS, "default in fcs/configs.py"


@dataclass(frozen=True)
class RunConfig:
    budget: float
    method: Method
    seed: int
    # "full": 60-epoch proxy. "early": forgetting counted in the first 10 epochs of that same run
    # (features still from epoch 60). CHEAP_TAGS: scores AND features from a separate 10- or 20-epoch proxy.
    # "el2n": EL2N difficulty (el2n.py) instead of forgetting; features still from the 60-epoch proxy.
    # "count" / "loss": forgetting count only (random tie-break) / mean training loss only.
    # "lossvar" / "lossdvar": variance / detrended variance of the per-epoch training loss.
    scores: str = "full"
    # Train with CRAIG-style weights: each selected example's loss is weighted by the number of
    # same-class pool examples it represents (its nearest neighbours in feature space).
    weighted: bool = False

    @property
    def subset_key(self) -> str:
        k = f"b{self.budget:g}_{self.method.key}"
        if self.scores != "full":
            k += f"_{self.scores}"
        if not self.method.deterministic:
            k += f"_s{self.seed}"
        return k

    @property
    def run_key(self) -> str:
        k = f"b{self.budget:g}_{self.method.key}"
        if self.scores != "full":
            k += f"_{self.scores}"
        if self.weighted:
            k += "_w"
        return k + f"_s{self.seed}"


def phase_a_methods() -> list[Method]:
    ms = [Method("random"), Method("fl")]
    ms += [Method("topk", d) for d in DIRECTIONS]
    ms += [Method("combined", d, lam) for d in DIRECTIONS for lam in LAMBDAS]
    ms += [Method("prefilter", d) for d in DIRECTIONS]
    return ms


def phase_a(budgets=BUDGETS) -> list[RunConfig]:
    return [RunConfig(b, m, 0) for b in budgets for m in phase_a_methods()]


def load_results(results_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(results_dir.glob("*.json")):
        r = read_json(p)
        out[r["run_key"]] = r
    return out


def choose(results: dict[str, dict], budget: float) -> dict:
    """Pick, by validation accuracy on Phase A (seed 0), the best lambda per direction and the
    better pre-filter direction. Raises if Phase A is incomplete for this budget."""
    def val(m: Method) -> float:
        key = RunConfig(budget, m, 0).run_key
        if key not in results:
            raise RuntimeError(f"Phase A result missing: {key}. Finish Phase A for budget {budget:g} first.")
        return results[key]["val_acc"]

    best_lam = {d: max(LAMBDAS, key=lambda lam: val(Method("combined", d, lam))) for d in DIRECTIONS}
    best_pref = max(DIRECTIONS, key=lambda d: val(Method("prefilter", d)))
    best_dir = max(DIRECTIONS, key=lambda d: val(Method("combined", d, best_lam[d])))
    return {"budget": budget, "best_lambda": best_lam, "best_prefilter": best_pref,
            "best_direction": best_dir}


def phase_b_methods(ch: dict) -> list[Method]:
    ms = [Method("random"), Method("fl")]
    ms += [Method("topk", d) for d in DIRECTIONS]
    ms += [Method("combined", d, ch["best_lambda"][d]) for d in DIRECTIONS]
    ms.append(Method("prefilter", ch["best_prefilter"]))
    return ms


def phase_b(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    out = []
    for b in budgets:
        ch = choose(results, b)
        out += [RunConfig(b, m, s) for m in phase_b_methods(ch) for s in seeds]
    return out


def ablation(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Early forgetting scores with the chosen lambda and direction (features stay the same)."""
    out = []
    for b in budgets:
        ch = choose(results, b)
        d = ch["best_direction"]
        m = Method("combined", d, ch["best_lambda"][d])
        out += [RunConfig(b, m, s, scores="early") for s in seeds]
    return out


def cheap(results: dict, budgets=BUDGETS, tags=CHEAP_TAGS, seeds=SEEDS) -> list[RunConfig]:
    """The chosen pre-filter with scores and features from each short proxy (10 / 20 epochs), all seeds."""
    return [RunConfig(b, Method("prefilter", choose(results, b)["best_prefilter"]), s, scores=t)
            for t in tags for b in budgets for s in seeds]


def keep_sweep(results: dict, budgets=BUDGETS) -> list[RunConfig]:
    """Pre-filter keep ratio sweep in the chosen direction, seed 0 (keep 0.4 is reused from Phase A)."""
    return [RunConfig(b, Method("prefilter", choose(results, b)["best_prefilter"], keep=kr), 0)
            for b in budgets for kr in KEEP_RATIOS if kr > b]


# ------------------------------------------------------------------ extensions

FULL_BUDGET = 1.0


def full_data() -> list[RunConfig]:
    """Reference: the same 200-epoch recipe on the whole pool (upper bound, one seed)."""
    return [RunConfig(FULL_BUDGET, Method("full"), 0)]


def window(budgets=BUDGETS) -> list[RunConfig]:
    """Middle-window pre-filter (Section 4.2): candidates = the 40% closest to rank 0.5, seed 0."""
    return [RunConfig(b, Method("prefilter", "mid", m=WINDOW_M), 0) for b in budgets]


def mid_lambdas() -> tuple[float, ...]:
    """λ values for the mid-difficulty sweep: the two middle values of the calibrated grid."""
    lams = sorted(LAMBDAS)
    return tuple(lams[1:3]) if len(lams) >= 4 else tuple(lams)


def mid_methods() -> list[Method]:
    return [Method("combined", "mid", lam, m=m) for m in MID_TARGETS for lam in mid_lambdas()]


def mid_sweep(budgets=BUDGETS) -> list[RunConfig]:
    """Section 3.3, step 1: FL + λ·(1 - |rank - m|) for every (m, λ), seed 0."""
    return [RunConfig(b, m, 0) for b in budgets for m in mid_methods()]


def choose_mid(results: dict[str, dict], budget: float) -> dict:
    """Best (m, λ) of the mid sweep by validation accuracy (seed 0). Raises if the sweep is incomplete."""
    best, best_val = None, -1.0
    for m in mid_methods():
        key = RunConfig(budget, m, 0).run_key
        if key not in results:
            raise RuntimeError(f"mid sweep result missing: {key}. Finish phase mid for budget {budget:g} first.")
        if results[key]["val_acc"] > best_val:
            best, best_val = m, results[key]["val_acc"]
    return {"budget": budget, "m": best.m, "lam": best.lam}


def mid_final(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Section 3.3, step 2: the best (m, λ) per budget with all seeds, plus its difficulty-only part
    (top-k of the same mid bonus) so the combined method can be compared with both of its parts."""
    out = []
    for b in budgets:
        cm = choose_mid(results, b)
        for meth in (Method("combined", "mid", cm["lam"], m=cm["m"]), Method("topk", "mid", m=cm["m"])):
            out += [RunConfig(b, meth, s) for s in seeds]
    return out


def el2n(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Section 3.5: replace the forgetting rank by the EL2N rank (features unchanged).

    Runs the pre-filter in BOTH directions (so the easy-vs-hard pattern can be compared between the
    two scores) and, if the mid sweep is finished, the best mid-difficulty setting. Also lists the
    matching forgetting-score runs for the same seeds; those already done in Phases A/B are skipped.
    """
    out = []
    for b in budgets:
        ms = [Method("prefilter", d) for d in DIRECTIONS]
        try:
            cm = choose_mid(results, b)
            ms.append(Method("combined", "mid", cm["lam"], m=cm["m"]))
        except RuntimeError:
            pass  # mid sweep not finished: EL2N is run for the pre-filter only
        for meth in ms:
            out += [RunConfig(b, meth, s, scores="el2n") for s in seeds]
            out += [RunConfig(b, meth, s) for s in seeds]
    return out



def concave(results: dict, budgets=BUDGETS) -> list[RunConfig]:
    """Bonus shape: the concave bonus lam * sqrt(mean bonus) instead of the modular lam * mean bonus,
    for the chosen direction and every λ of the grid, seed 0 (compare with the Phase A runs)."""
    out = []
    for b in budgets:
        d = choose(results, b)["best_direction"]
        out += [RunConfig(b, Method("combined", d, lam, shape="sqrt"), 0) for lam in LAMBDAS]
    return out


def weights(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """CRAIG-style weighted training for FL and for the chosen FL + λ·score subset (same subsets
    as Phase B, only the loss weights change)."""
    out = []
    for b in budgets:
        ch = choose(results, b)
        d = ch["best_direction"]
        for meth in (Method("fl"), Method("combined", d, ch["best_lambda"][d])):
            out += [RunConfig(b, meth, s, weighted=True) for s in seeds]
    return out


# ------------------------------------------------------------------ merged-repo extensions

# Equal-compute random: a larger random subset that costs about as much as the cheap pipeline
# (10-epoch proxy + greedy + training the selected subset). Keyed by the main budget.
EQUAL_BUDGETS = {0.1: 0.15, 0.3: 0.35}
# Pre-filter keep ratio re-run with all seeds (0.6 was best or tied in the seed-0 keep sweep).
KEEP_FINAL = 0.6
# Simpler difficulty scores from the same 60-epoch proxy run (seed 0, chosen pre-filter).
SCORE_VARIANTS = ("count", "loss")
# Budget sweep: does the best target difficulty m move from easy to hard as the budget grows?
# m = 0 is the easy bonus, m = 1 the hard bonus, anything between is the mid bonus 1 - |rank - m|.
SWEEP_BUDGETS = (0.02, 0.05, 0.1, 0.3, 0.5)
SWEEP_TARGETS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Loss-trajectory scores (fcs/scores.py), compared with forgetting on the chosen settings.
TRAJ_SCORES = ("loss", "lossvar", "lossdvar")


def equal_compute(budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Random at the larger budget that costs about as much as the cheap pipeline, all seeds."""
    return [RunConfig(EQUAL_BUDGETS[b], Method("random"), s) for b in budgets if b in EQUAL_BUDGETS
            for s in seeds]


def keep_final(results: dict, budgets=BUDGETS, seeds=SEEDS, keep: float = KEEP_FINAL) -> list[RunConfig]:
    """The chosen pre-filter direction with keep ratio KEEP_FINAL, all seeds (seed 0 is shared
    with the keep sweep)."""
    return [RunConfig(b, Method("prefilter", choose(results, b)["best_prefilter"], keep=keep), s)
            for b in budgets for s in seeds if keep > b]


def score_variants(results: dict, budgets=BUDGETS) -> list[RunConfig]:
    """The chosen pre-filter with count-only and loss-only difficulty, seed 0."""
    return [RunConfig(b, Method("prefilter", choose(results, b)["best_prefilter"]), 0, scores=v)
            for b in budgets for v in SCORE_VARIANTS]


def stochastic(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Stochastic greedy (same objective, faster) for the chosen pre-filter and, if the mid sweep is
    finished, the best mid setting; all seeds (each seed draws its own subset)."""
    out = []
    for b in budgets:
        ms = [Method("prefilter", choose(results, b)["best_prefilter"], solver="stochastic")]
        try:
            cm = choose_mid(results, b)
            ms.append(Method("combined", "mid", cm["lam"], m=cm["m"], solver="stochastic"))
        except RuntimeError:
            pass
        out += [RunConfig(b, m, s) for m in ms for s in seeds]
    return out


def target_method(name: str, m: float, lam: float = 0.0, keep: float = PREFILTER_KEEP) -> Method:
    """Method rewarding target difficulty m; m = 0 / 1 map to the easy / hard runs of Phase A, so
    those runs are shared instead of repeated."""
    d = "easy" if m == 0 else "hard" if m == 1 else "mid"
    return Method(name, d, lam if name == "combined" else 0.0, keep=keep, m=m if d == "mid" else 0.5)


def sweep_keep(budget: float) -> float:
    """Pre-filter keep ratio for the budget sweep: 0.4 as in the main runs, budget + 0.2 above 30%."""
    return PREFILTER_KEEP if budget <= 0.3 else round(min(0.9, budget + 0.2), 2)


def sweep_methods() -> list[Method]:
    return [target_method("combined", m, lam) for m in SWEEP_TARGETS for lam in mid_lambdas()]


def budget_sweep(budgets=SWEEP_BUDGETS) -> list[RunConfig]:
    """Step 1: FL + λ·bonus(m) for every m in SWEEP_TARGETS and both mid λ, seed 0."""
    return [RunConfig(b, m, 0) for b in budgets for m in sweep_methods()]


def choose_sweep(results: dict[str, dict], budget: float) -> dict:
    best, best_val = None, -1.0
    for meth in sweep_methods():
        key = RunConfig(budget, meth, 0).run_key
        if key not in results:
            raise RuntimeError(f"budget sweep result missing: {key}. Run group budgets (step 1) first.")
        if results[key]["val_acc"] > best_val:
            best, best_val = meth, results[key]["val_acc"]
    m = 0.0 if best.direction == "easy" else 1.0 if best.direction == "hard" else best.m
    return {"budget": budget, "m": m, "lam": best.lam, "method": best}


def budget_final(results: dict, budgets=SWEEP_BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Step 2: per budget, the best (m, λ) and its parts (top-k at m, pre-filter at m), random and FL."""
    out = []
    for b in budgets:
        ch = choose_sweep(results, b)
        ms = [Method("random"), Method("fl"), ch["method"], target_method("topk", ch["m"]),
              target_method("prefilter", ch["m"], keep=sweep_keep(b))]
        out += [RunConfig(b, m, s) for m in ms for s in seeds]
    return out


def trajectory(results: dict, budgets=BUDGETS, seeds=SEEDS) -> list[RunConfig]:
    """Loss-trajectory scores vs forgetting: the chosen pre-filter and, if the mid sweep is finished,
    the best mid setting and its top-k part, with every TRAJ_SCORES score (and forgetting) and all seeds."""
    out = []
    for b in budgets:
        ms = [Method("prefilter", choose(results, b)["best_prefilter"])]
        try:
            cm = choose_mid(results, b)
            ms += [Method("combined", "mid", cm["lam"], m=cm["m"]), Method("topk", "mid", m=cm["m"])]
        except RuntimeError:
            pass
        for meth in ms:
            for sc in ("full",) + TRAJ_SCORES:
                out += [RunConfig(b, meth, s, scores=sc) for s in seeds]
    return out
