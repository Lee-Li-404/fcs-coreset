"""Resumable experiment runner.

Each finished run writes <work-dir>/results/<run_key>.json. Runs that already have a result are
skipped, and a claim file stops two machines sharing the folder from doing the same run.

    python run.py --phase A                    # Phase A, both budgets
    python run.py --phase A --budgets 0.3      # only the 30% runs (e.g. a second Colab account)
    python run.py --phase B                    # needs Phase A finished for those budgets
    python run.py --phase ablation             # early forgetting scores (first 10 proxy epochs)
    python run.py --phase cheap                # pre-filter with the 10- and 20-epoch proxies (proxy.py --tag e10 / e20)
    python run.py --phase cheap --proxy-tags e20   # only one of them
    python run.py --phase keep                 # pre-filter keep ratio sweep (seed 0)
    python run.py --phase window               # middle-window pre-filter (seed 0)
    python run.py --phase full                 # reference: the same recipe on the whole pool (1 run)
    python run.py --phase mid                  # Section 3.3: mid-difficulty bonus, sweep of (m, λ), seed 0
    python run.py --phase midfinal             # Section 3.3: best (m, λ) and its top-k part, 3 seeds
    python run.py --phase el2n                 # Section 3.5: EL2N scores instead of forgetting (needs el2n.py)
    python run.py --phase concave              # bonus shape: concave (sqrt) instead of modular, seed 0
    python run.py --phase weights              # CRAIG-style weighted loss for FL and the chosen FL+λ subset
    python run.py --phase A --dry-run          # list what would run
    python run.py --phase B --seeds 0          # fewer seeds, if GPU time is short

Merged-repo extensions:
    python run.py --phase equal                # random at the equal-compute budgets (15% / 35%), 3 seeds
    python run.py --phase keepB                # chosen pre-filter with keep 60%, 3 seeds
    python run.py --phase scorevar             # chosen pre-filter with count-only / loss-only scores, seed 0
    python run.py --phase stoch                # stochastic greedy for the chosen settings, 3 seeds
    python run.py --phase sweep                # budget sweep 2-50%: every target difficulty m, seed 0
    python run.py --phase sweepfinal           # budget sweep: best m per budget and its parts, 3 seeds
    python run.py --phase traj                 # loss-trajectory scores (mean / variance / detrended), 3 seeds

Section 3.4 (re-selection during training) is in dynamic.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fcs import configs as C
from fcs.data import load_cifar10
from fcs.scores import trajectory_scores
from fcs.select import coverage_stats, forgetting_rank, select_subset, value_rank
from fcs.train import TrainConfig, train_model
from fcs.utils import Claim, device_name, get_device, set_seed, sync, write_json_atomic


def load_proxy(work: Path, need: set | frozenset = frozenset()) -> dict:
    """Ranks and features per score type: rank_<scores>, features_<scores>. `need` lists the score
    types beyond full / early that the runs use (CHEAP_TAGS, el2n, count, loss, lossvar, lossdvar)."""
    p = work / "proxy" / "proxy.npz"
    if not p.exists():
        raise SystemExit(f"{p} not found. Run proxy.py first (or point --work-dir at the shared folder).")
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["rank_full"] = forgetting_rank(d["labels"], d["forgets_full"], d["never_full"], d["loss_full"])
    d["rank_early"] = forgetting_rank(d["labels"], d["forgets_early"], d["never_early"], d["loss_early"])
    d["features"] = d["features"].astype(np.float32)
    d["features_full"] = d["features_early"] = d["features"]
    for t in C.CHEAP_TAGS:
        if t not in need:
            continue
        pc = work / "proxy" / f"proxy_{t}.npz"
        if not pc.exists():
            raise SystemExit(f"{pc} not found. Run: python proxy.py --epochs {C.cheap_epochs(t)} --tag {t}")
        zc = np.load(pc)
        if not np.array_equal(zc["pool_idx"], d["pool_idx"]):
            raise SystemExit(f"{pc} uses a different pool split than proxy.npz")
        d[f"rank_{t}"] = forgetting_rank(zc["labels"], zc["forgets_full"], zc["never_full"], zc["loss_full"])
        d[f"features_{t}"] = zc["features"].astype(np.float32)
    if "el2n" in need:
        pe = work / "proxy" / "el2n.npz"
        if not pe.exists():
            raise SystemExit(f"{pe} not found. Run: python el2n.py --work-dir {work}")
        ze = np.load(pe)
        if not np.array_equal(ze["pool_idx"], d["pool_idx"]):
            raise SystemExit(f"{pe} uses a different pool split than proxy.npz")
        d["rank_el2n"] = value_rank(d["labels"], ze["el2n"])
        d["features_el2n"] = d["features"]  # only the difficulty score changes
    n = len(d["labels"])
    if "count" in need:  # forgetting count only, ties broken at random (fixed seed)
        d["rank_count"] = forgetting_rank(d["labels"], d["forgets_full"], d["never_full"],
                                          np.random.default_rng(0).random(n))
        d["features_count"] = d["features"]
    # mean training loss is in proxy.npz already; the variances need the per-epoch trajectory
    sc = {"loss": d["loss_full"]}
    if need & {"lossvar", "lossdvar"}:
        sc = trajectory_scores(load_trajectory(work, d))
    if need & {"loss", "lossvar", "lossdvar"}:
        for k in ("loss", "lossvar", "lossdvar"):
            if k in need:
                d[f"rank_{k}"] = value_rank(d["labels"], sc[k])
                d[f"features_{k}"] = d["features"]
    return d


def load_trajectory(work: Path, d: dict):
    """Per-epoch training losses [epochs, n] of the 60-epoch proxy: from proxy.npz, or from
    proxy_traj.npz (a second run, for a proxy.npz made before loss_traj was recorded)."""
    if "loss_traj" in d:
        return d["loss_traj"]
    pt = work / "proxy" / "proxy_traj.npz"
    if not pt.exists():
        raise SystemExit("proxy.npz has no loss trajectory. Run: python proxy.py --tag traj "
                         f"--work-dir {work}   (or re-run proxy.py --force)")
    zt = np.load(pt)
    if not np.array_equal(zt["pool_idx"], d["pool_idx"]):
        raise SystemExit(f"{pt} uses a different pool split than proxy.npz")
    return zt["loss_traj"]


def get_subset(rc: C.RunConfig, proxy: dict, work: Path, device: torch.device):
    """Load the cached subset or compute it. Returns (pool positions, selection seconds)."""
    path = work / "subsets" / f"{rc.subset_key}.npz"
    if path.exists():
        z = np.load(path)
        return z["pos"], float(z["select_time_s"])
    rank, feats = proxy[f"rank_{rc.scores}"], proxy[f"features_{rc.scores}"]
    sync(device)
    t0 = time.time()
    pos = select_subset(rc.method, rc.budget, proxy["labels"], rank, feats, device, seed=rc.seed)
    sync(device)
    dt = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, pos=pos, select_time_s=dt)
    tmp.replace(path)
    return pos, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["A", "B", "ablation", "cheap", "keep", "window", "full", "mid", "midfinal", "el2n",
                             "concave", "weights", "equal", "keepB", "scorevar", "stoch", "sweep",
                             "sweepfinal", "traj"])
    ap.add_argument("--budgets", type=float, nargs="+", default=None,
                    help="default: 0.1 0.3 (sweep / sweepfinal: 0.02 0.05 0.1 0.3 0.5)")
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--proxy-tags", nargs="+", default=list(C.CHEAP_TAGS), choices=list(C.CHEAP_TAGS),
                    help="phase cheap: which short proxies to use")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS),
                    help="seeds for the multi-seed phases (B, ablation, cheap, midfinal, el2n)")
    ap.add_argument("--width", type=int, default=64,
                    help="ResNet-18 base width. Leave at 64; smaller values are only for CPU pipeline checks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--claim-timeout-h", type=float, default=0.25,
                    help="a claim not refreshed for this many hours is abandoned (live runs refresh it every minute)")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.budgets is None:
        args.budgets = list(C.SWEEP_BUDGETS if args.phase in ("sweep", "sweepfinal") else C.BUDGETS)
    work = Path(args.work_dir)
    grid, src = C.use_grid(work)
    print(f"λ grid {grid} (from {src})")
    res_dir = work / "results"
    results = C.load_results(res_dir) if res_dir.exists() else {}

    try:
        if args.phase == "A":
            runs = C.phase_a(args.budgets)
        elif args.phase == "B":
            runs = C.phase_b(results, args.budgets, args.seeds)
        elif args.phase == "ablation":
            runs = C.ablation(results, args.budgets, args.seeds)
        elif args.phase == "cheap":
            runs = C.cheap(results, args.budgets, args.proxy_tags, args.seeds)
        elif args.phase == "keep":
            runs = C.keep_sweep(results, args.budgets)
        elif args.phase == "window":
            runs = C.window(args.budgets)
        elif args.phase == "full":
            runs = C.full_data()
        elif args.phase == "mid":
            runs = C.mid_sweep(args.budgets)
        elif args.phase == "midfinal":
            runs = C.mid_final(results, args.budgets, args.seeds)
        elif args.phase == "concave":
            runs = C.concave(results, args.budgets)
        elif args.phase == "weights":
            runs = C.weights(results, args.budgets, args.seeds)
        elif args.phase == "equal":
            runs = C.equal_compute(args.budgets, args.seeds)
        elif args.phase == "keepB":
            runs = C.keep_final(results, args.budgets, args.seeds)
        elif args.phase == "scorevar":
            runs = C.score_variants(results, args.budgets)
        elif args.phase == "stoch":
            runs = C.stochastic(results, args.budgets, args.seeds)
        elif args.phase == "sweep":
            runs = C.budget_sweep(args.budgets)
        elif args.phase == "sweepfinal":
            runs = C.budget_final(results, args.budgets, args.seeds)
        elif args.phase == "traj":
            runs = C.trajectory(results, args.budgets, args.seeds)
        else:
            runs = C.el2n(results, args.budgets, args.seeds)
            if not any(r.method.direction == "mid" for r in runs):
                print("note: phase mid is not finished for these budgets, so EL2N is run for the "
                      "pre-filter only. Re-run this phase after phase mid to add the mid-difficulty setting.")
    except RuntimeError as e:  # an earlier phase is not finished yet
        raise SystemExit(f"cannot start phase {args.phase}: {e}")

    runs = list({r.run_key: r for r in runs}.values())  # a run listed twice is done once
    todo = [r for r in runs if r.run_key not in results]
    print(f"phase {args.phase}: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to do")
    if args.dry_run:
        for r in todo:
            print("  ", r.run_key)
        return
    if not todo:
        return

    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device: {device_name(device)}")
    proxy = load_proxy(work, need={r.scores for r in todo})
    data = load_cifar10(args.data_dir, device)
    pool_t = torch.from_numpy(proxy["pool_idx"]).to(device)
    val_t = torch.from_numpy(proxy["val_idx"]).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    evals = {"val": (data.x_train[val_t], data.y_train[val_t]), "test": (data.x_test, data.y_test)}
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, log_every=max(1, args.epochs // 10),
                      width=args.width)

    n_done = 0
    pending = list(todo)
    while pending:
        waiting = []
        for rc in pending:
            out = res_dir / f"{rc.run_key}.json"
            if out.exists():
                continue
            claim = Claim(res_dir / ".claims" / f"{rc.run_key}.claim", args.claim_timeout_h)
            if not claim.try_acquire():
                print(f"skip {rc.run_key} for now (claimed; taken over if idle for "
                      f"{args.claim_timeout_h * 60:g} min)", flush=True)
                waiting.append(rc)
                continue
            try:
                pos, sel_time = get_subset(rc, proxy, work, device)
                print(f"\n=== {rc.run_key}  n={len(pos)}  selection {sel_time:.1f}s", flush=True)
                set_seed(1000 + rc.seed)
                pos_t = torch.from_numpy(pos).to(device)
                sw = None
                if rc.weighted:
                    _, w = coverage_stats(pos, proxy["labels"], proxy[f"features_{rc.scores}"], device)
                    sw = torch.from_numpy(w.astype(np.float32)).to(device)
                    print(f"    coverage weights: min {w.min():.2f}  median {np.median(w):.2f}  max {w.max():.2f}",
                          flush=True)
                _, info = train_model(x_pool[pos_t], y_pool[pos_t], cfg, device, eval_sets=evals,
                                      sample_weight=sw)
                rec = {
                    "run_key": rc.run_key, "budget": rc.budget, "method": rc.method.name,
                    "method_key": rc.method.key, "direction": rc.method.direction, "lam": rc.method.lam,
                    "keep": rc.method.keep if rc.method.name == "prefilter" else None,
                    "m": rc.method.m if rc.method.direction == "mid" else None, "width": args.width,
                    "shape": rc.method.shape, "weighted": rc.weighted, "solver": rc.method.solver,
                    "scores": rc.scores, "seed": rc.seed, "n_selected": int(len(pos)),
                    "select_time_s": sel_time, "epochs": args.epochs, "batch_size": args.batch_size,
                    "device": device_name(device), "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **info,
                }
                write_json_atomic(out, rec)
                print(f"--> val {info['val_acc']:.4f}  test {info['test_acc']:.4f}  "
                      f"train {info['train_time_s'] / 60:.1f} min", flush=True)
            finally:
                claim.release()
            n_done += 1
            if args.max_runs and n_done >= args.max_runs:
                return
        # Runs claimed elsewhere: either another machine finishes them, or the claim goes stale
        # (e.g. left by a disconnect) and we take it over. Wait rather than exit with gaps.
        pending = [rc for rc in waiting if not (res_dir / f"{rc.run_key}.json").exists()]
        if pending:
            wait_s = min(60.0, max(2.0, args.claim_timeout_h * 3600 / 4))
            print(f"waiting for {len(pending)} claimed run(s): {', '.join(r.run_key for r in pending)}",
                  flush=True)
            time.sleep(wait_s)

if __name__ == "__main__":
    main()
