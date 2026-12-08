"""One entry point for every experiment: setup once, then run groups, everything, or resume.

    python pipeline.py setup                  # CIFAR-10, self-test, 60-epoch proxy, λ grid
    python pipeline.py list                   # groups, their steps, and what is done
    python pipeline.py run main mid           # run these groups (plus anything they need first)
    python pipeline.py run all                # every group, in order
    python pipeline.py resume                 # continue the last `run` from where it stopped

Options (put them after the command):
    --work-dir DIR     results, subsets, proxy files (default: work). On Colab, a Drive folder.
    --data-dir DIR     CIFAR-10 (default: data)
    --seeds 0 1 2      seeds of the multi-seed steps (default: 0 1 2)
    --calibrate        setup: calibrate the λ grid on this proxy instead of the presentation grid
    --redo             re-check steps marked done (finished runs are still never repeated)
    --dry-run          print the steps without running them
    --smoke            tiny CPU check of the whole pipeline (narrow net, 1-3 epochs, 100 images
                       per class, work dir work_smoke). Numbers are meaningless; it only tests the code.

Every step is safe to re-run: run.py and dynamic.py skip runs that already have a result file,
and proxy / EL2N files are only computed once. A step that finishes is recorded in
<work-dir>/pipeline_state.json, so `resume` (or the same `run` command) skips it next time. If a
session dies in the middle of a step, that step restarts and skips its finished runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
PRESENTATION_LAMBDAS = [0.001, 0.01, 0.02, 0.05]


@dataclass
class Step:
    name: str
    cmd: list[str] | None = None       # a script and its arguments (run with this Python)
    func: object = None                # or a Python function(ctx) -> None
    when: object = None                # optional function(ctx) -> bool: skip the step if False
    always: bool = False               # never marked done (analysis steps: re-run every time)


@dataclass
class Group:
    name: str
    about: str
    hours: str                         # rough T4 time, for planning
    needs: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)


# ---------------------------------------------------------------- helpers used by steps

def download_cifar(ctx):
    from torchvision.datasets import CIFAR10
    CIFAR10(ctx.data, train=True, download=True)
    CIFAR10(ctx.data, train=False, download=True)


def write_lambdas(ctx):
    p = Path(ctx.work) / "lambdas.json"
    if p.exists():
        print(f"{p} exists: {json.loads(p.read_text())['lambdas']}")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"lambdas": PRESENTATION_LAMBDAS, "source": "presentation grid (pipeline.py)"}, indent=2))
    print(f"wrote {p}: {PRESENTATION_LAMBDAS}")


def lacks_trajectory(ctx) -> bool:
    work = Path(ctx.work) / "proxy"
    if (work / "proxy_traj.npz").exists():
        return False
    p = work / "proxy.npz"
    return p.exists() and "loss_traj" not in np.load(p).files


# ---------------------------------------------------------------- the groups

def build_groups(ctx) -> dict[str, Group]:
    w, d = ["--work-dir", ctx.work], ["--data-dir", ctx.data]
    seeds = ["--seeds", *map(str, ctx.seeds)]
    dev = ["--device", "cpu"] if ctx.smoke else []
    train = (["--epochs", "1", "--width", "8"] if ctx.smoke else []) + dev
    proxy_small = ["--width", "8", "--pool-per-class", "100", "--early-epoch", "2"] + dev if ctx.smoke else []

    def phase(p, multi_seed=True):
        return Step(f"run.py --phase {p}", ["run.py", "--phase", p, *w, *d, *train, *(seeds if multi_seed else [])])

    def proxy(tag=None, epochs=None):
        ep = epochs if epochs is not None else (3 if ctx.smoke else 60)
        a = ["proxy.py", *w, *d, "--epochs", str(ep), *proxy_small]
        if tag:
            a += ["--tag", tag]
        return Step(f"proxy.py {'--tag ' + tag if tag else '(60 epochs)'}", a)

    calibrate = Step("calibrate_lambda.py --save", ["calibrate_lambda.py", *w, "--save", *dev])
    G = [
        Group("setup", "CIFAR-10, self-test, the 60-epoch proxy, λ grid", "0.3", [], [
            Step("download CIFAR-10", func=download_cifar),
            Step("selftest.py", ["selftest.py"]),
            proxy(),
            calibrate if ctx.calibrate else Step("λ grid = presentation grid", func=write_lambdas),
        ]),
        Group("main", "Sec 3.1-3.2: Phase A (λ / direction sweep, seed 0) and Phase B (3 seeds)", "9",
              ["setup"], [phase("A", False), phase("B")]),
        Group("mid", "Sec 3.3: mid-difficulty bonus sweep of (m, λ), then best + its top-k part, 3 seeds", "3",
              ["setup"], [phase("mid", False), phase("midfinal")]),
        Group("prefilter", "Pre-filter keep-ratio sweep and middle-window pre-filter (seed 0)", "1.5",
              ["main"], [phase("keep", False), phase("window", False)]),
        Group("scores", "Sec 3.5: early forgetting, 10/20-epoch proxies, EL2N", "5", ["main", "mid"], [
            phase("ablation"),
            proxy("e10", 10 if not ctx.smoke else 2), proxy("e20", 20 if not ctx.smoke else 3),
            phase("cheap"),
            Step("el2n.py", ["el2n.py", *w, *d] + (["--epochs", "1", "--runs", "2", "--schedule-epochs", "3",
                                                    "--width", "8"] + dev if ctx.smoke else [])),
            phase("el2n"),
        ]),
        Group("variants", "Concave bonus, CRAIG-style weighted training, full-data reference", "4", ["main"],
              [phase("concave", False), phase("weights"), phase("full", False)]),
        Group("extras", "Equal-compute random, keep 60%, count/loss-only scores, stochastic greedy", "4",
              ["main", "mid"], [phase("equal"), phase("keepB"), phase("scorevar", False), phase("stoch")]),
        Group("budgets", "Budget sweep 2/5/10/30/50%: best target difficulty m per budget", "15",
              ["setup"], [phase("sweep", False), phase("sweepfinal")]),
        Group("trajectory", "Loss-trajectory scores (mean loss, loss variance, detrended) vs forgetting", "7",
              ["main", "mid"], [Step("proxy.py --tag traj (only if proxy.npz has no trajectory)",
                                     proxy("traj").cmd, when=lacks_trajectory), phase("traj")]),
        Group("dynamic", "Sec 3.4: re-selection during training (random vs FL + mid curriculum)", "1",
              ["mid"], [Step("dynamic.py", ["dynamic.py", *w, *d, *seeds, *dev] +
                             (["--epochs", "2", "--reselect-every", "1", "--width", "8"] if ctx.smoke else []))]),
        Group("qualitative", "What each method selects: rank histograms, image grids, coverage swaps", "0.1",
              ["setup"], [Step("qualitative.py", ["qualitative.py", *w, *d, *dev], always=True),
                          Step("explain_flip.py", ["explain_flip.py", *w, *d], always=True)]),
        Group("bench", "Greedy timing / memory scan (dense, lazy, stochastic, pre-filter)", "0.5", ["setup"], [
            Step("bench_greedy.py", ["bench_greedy.py", *w, *dev] + (["--n", "500", "1000"] if ctx.smoke else []))]),
        Group("analyze", "Tables and figures from whatever results exist", "0", [], [
            Step("analyze.py", ["analyze.py", *w], always=True),
            Step("analyze_extra.py", ["analyze_extra.py", *w], always=True),
            Step("report_tables.py", ["report_tables.py", *w], always=True),
        ]),
    ]
    return {g.name: g for g in G}


ORDER = ["setup", "main", "mid", "prefilter", "scores", "variants", "extras", "budgets", "trajectory",
         "dynamic", "qualitative", "bench", "analyze"]


# ---------------------------------------------------------------- state and execution

class State:
    def __init__(self, work: str):
        self.path = Path(work) / "pipeline_state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"done": {}, "last_run": None}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)

    @staticmethod
    def key(group: str, step: Step) -> str:
        return f"{group} :: " + (" ".join(step.cmd) if step.cmd else step.name)

    def is_done(self, group, step) -> bool:
        return self.key(group, step) in self.data["done"]

    def mark(self, group, step):
        self.data["done"][self.key(group, step)] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()


def expand(names: list[str], groups: dict[str, Group]) -> list[str]:
    """The requested groups plus everything they need, in pipeline order."""
    want = set()

    def add(n):
        if n not in groups:
            raise SystemExit(f"unknown group '{n}'. Groups: {', '.join(ORDER)}")
        if n in want:
            return
        want.add(n)
        for m in groups[n].needs:
            add(m)
    for n in names:
        for m in (ORDER if n == "all" else [n]):
            add(m)
    return [n for n in ORDER if n in want]


def run_step(group: str, step: Step, ctx, state: State) -> None:
    if step.when is not None and not step.when(ctx):
        print(f"  - {step.name}: not needed")
        return
    if not step.always and not ctx.redo and state.is_done(group, step):
        print(f"  ✓ {step.name}: done earlier")
        return
    print(f"\n▶ [{group}] {step.name}", flush=True)
    if ctx.dry_run:
        print("   ", " ".join([PY, *step.cmd]) if step.cmd else f"(python function {step.func.__name__})")
        return
    t0 = time.time()
    if step.cmd:
        r = subprocess.run([PY, *step.cmd], cwd=HERE)
        if r.returncode != 0:
            raise SystemExit(f"\n✗ [{group}] {step.name} failed (exit {r.returncode}). Fix the problem, then run:\n"
                             f"    python pipeline.py resume {ctx.cli_opts}")
    else:
        try:
            step.func(ctx)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"\n✗ [{group}] {step.name} failed: {e!r}. Fix the problem, then run:\n"
                             f"    python pipeline.py resume {ctx.cli_opts}")
    if not step.always:
        state.mark(group, step)
    print(f"  ✓ {step.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_groups(names: list[str], ctx, state: State) -> None:
    groups = build_groups(ctx)
    todo = expand(names, groups)
    extra = [g for g in todo if g not in names and "all" not in names]
    if extra:
        print(f"also running prerequisites: {', '.join(extra)} (finished steps are skipped)")
    if not ctx.dry_run:
        state.data["last_run"] = names
        state.save()
    for g in todo:
        print(f"\n━━ group {g}: {groups[g].about}", flush=True)
        for step in groups[g].steps:
            run_step(g, step, ctx, state)
    print("\nall requested groups finished. Tables and figures: "
          f"{Path(ctx.work) / 'analysis'} (python pipeline.py run analyze)")


def count_results(work: str) -> int:
    p = Path(work) / "results"
    return len(list(p.glob("*.json"))) if p.exists() else 0


def show(ctx, state: State) -> None:
    groups = build_groups(ctx)
    print(f"work dir: {ctx.work}   finished training runs: {count_results(ctx.work)}   "
          f"last run: {state.data.get('last_run')}\n")
    for n in ORDER:
        g = groups[n]
        steps = [s for s in g.steps if not s.always]
        done = sum(state.is_done(n, s) for s in steps)
        mark = "✓" if steps and done == len(steps) else "·" if done == 0 else "…"
        needs = f"  (needs {', '.join(g.needs)})" if g.needs else ""
        print(f"{mark} {n:<12} ~{g.hours:>4} h on a T4  {g.about}{needs}")
        for s in g.steps:
            st = "always re-run" if s.always else ("done " + state.data["done"][State.key(n, s)]) \
                if state.is_done(n, s) else "pending"
            print(f"      {s.name:<58} {st}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "run", "resume", "list", "status"])
    ap.add_argument("groups", nargs="*", help="for run: group names, or all")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ctx = ap.parse_args()
    ctx.work = ctx.work_dir or ("work_smoke" if ctx.smoke else "work")
    ctx.data = ctx.data_dir
    if ctx.smoke and ctx.seeds == [0, 1, 2]:
        ctx.seeds = [0, 1]
    ctx.cli_opts = " ".join(a for a in sys.argv[2:] if a not in ctx.groups)
    state = State(ctx.work)

    if ctx.command in ("list", "status"):
        show(ctx, state)
    elif ctx.command == "setup":
        run_groups(["setup"], ctx, state)
    elif ctx.command == "run":
        if not ctx.groups:
            raise SystemExit(f"which groups? e.g. python pipeline.py run main mid   (or: run all)\n"
                             f"groups: {', '.join(ORDER)}")
        run_groups(ctx.groups, ctx, state)
    else:  # resume
        last = state.data.get("last_run")
        if not last:
            raise SystemExit("nothing to resume yet: start with python pipeline.py run <groups> (or run all)")
        print(f"resuming: {' '.join(last)}")
        run_groups(last, ctx, state)


if __name__ == "__main__":
    main()
