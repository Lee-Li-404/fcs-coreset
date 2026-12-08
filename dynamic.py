"""Section 3.4: re-select the training subset during training.

Every `--reselect-every` epochs the subset (budget x pool, class-balanced) is chosen again. The
number of SGD steps and the LR schedule are those of a fixed subset of the same size, so the
methods below differ only in which examples each period uses:

  dyn_random   a fresh uniform random subset per class each time (the baseline to beat)
  dyn_mid      FL + λ·(1 - |rank - m|) greedy, where rank is the within-class rank of the CURRENT
               model's loss on the pool (one forward pass, no augmentation), and the target
               difficulty m moves linearly from --m-start to --m-end over training (a curriculum)
  dyn_fl       the same greedy with λ = 0: coverage only (shows what the difficulty term adds)

The first subset of every method is random, because an untrained model has no useful loss or
features. Coverage uses the current model's penultimate features (`--features current`, no proxy
run needed) or the 60-epoch proxy's features (`--features proxy`).

Compare with the fixed-subset runs of run.py with care: over training a dynamic method uses many
more than budget x pool distinct examples (reported as "distinct"), and needs the whole pool to
stay available. The matching fixed-subset baseline is `random` in Phase B.

    python dynamic.py --work-dir work                       # 10% budget, dyn_random + dyn_mid, 3 seeds
    python dynamic.py --work-dir work --methods dyn_fl      # add the coverage-only variant
    python dynamic.py --work-dir work --dry-run

Results: <work-dir>/results_dyn/<run_key>.json (resumable, same claim files as run.py).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fcs import configs as C
from fcs.data import load_cifar10
from fcs.select import Method, class_budgets, select_subset, value_rank
from fcs.train import TrainConfig, pool_stats, train_dynamic
from fcs.utils import Claim, device_name, get_device, set_seed, write_json_atomic

METHODS = ("dyn_random", "dyn_mid", "dyn_fl")


def target_m(sel_index: int, n_sel: int, m_start: float, m_end: float) -> float:
    """Target difficulty for selection number sel_index (1 .. n_sel-1; selection 0 is random)."""
    if n_sel <= 2:
        return m_start
    return m_start + (m_end - m_start) * (sel_index - 1) / (n_sel - 2)


def default_lam(work: Path, budget: float) -> tuple[float, str]:
    """λ for dyn_mid: the one chosen by the mid sweep if it is finished, else the smaller mid-sweep λ."""
    res_dir = work / "results"
    if res_dir.exists():
        try:
            return C.choose_mid(C.load_results(res_dir), budget)["lam"], "chosen by phase mid"
        except RuntimeError:
            pass
    return C.mid_lambdas()[0], "phase mid not finished: smaller mid-sweep λ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--methods", nargs="+", default=["dyn_random", "dyn_mid"], choices=list(METHODS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--reselect-every", type=int, default=20, help="epochs between re-selections")
    ap.add_argument("--lam", type=float, default=None, help="dyn_mid: weight of the difficulty bonus")
    ap.add_argument("--m-start", type=float, default=0.25, help="dyn_mid: target difficulty at the start")
    ap.add_argument("--m-end", type=float, default=0.75, help="dyn_mid: target difficulty at the end")
    ap.add_argument("--features", default="current", choices=["current", "proxy"],
                    help="features used for coverage: the model being trained, or the 60-epoch proxy")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width", type=int, default=64,
                    help="ResNet-18 base width. Leave at 64; smaller values are only for CPU pipeline checks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--claim-timeout-h", type=float, default=0.25)
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    C.use_grid(work)
    lam, lam_src = (args.lam, "given") if args.lam is not None else default_lam(work, args.budget)
    res_dir = work / "results_dyn"
    tag = f"b{args.budget:g}"
    runs = [(m, s, f"{tag}_{m}_R{args.reselect_every}_s{s}") for m in args.methods for s in args.seeds]
    todo = [r for r in runs if not (res_dir / f"{r[2]}.json").exists()]
    print(f"dynamic: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to do   "
          f"(dyn_mid λ = {lam:g}, {lam_src})")
    if args.dry_run:
        for r in todo:
            print("  ", r[2])
        return
    if not todo:
        return

    proxy_path = work / "proxy" / "proxy.npz"
    if not proxy_path.exists():
        raise SystemExit(f"{proxy_path} not found. Run proxy.py first (it defines the pool / validation split).")
    z = np.load(proxy_path)
    pool_idx, val_idx, labels = z["pool_idx"], z["val_idx"], z["labels"]
    proxy_feats = z["features"].astype(np.float32) if args.features == "proxy" else None

    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device: {device_name(device)}")
    amp = device.type == "cuda"
    data = load_cifar10(args.data_dir, device)
    pool_t = torch.from_numpy(pool_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    evals = {"val": (data.x_train[val_t], data.y_train[val_t]), "test": (data.x_test, data.y_test)}
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, log_every=max(1, args.epochs // 10),
                      width=args.width)
    k = sum(class_budgets(labels, args.budget).values())
    dummy_rank = np.zeros(len(labels))

    n_done = 0
    for method, seed, key in todo:
        out = res_dir / f"{key}.json"
        if out.exists():
            continue
        claim = Claim(res_dir / ".claims" / f"{key}.claim", args.claim_timeout_h)
        if not claim.try_acquire():
            print(f"skip {key} (claimed by another session; run this script again later)", flush=True)
            continue
        try:
            print(f"\n=== {key}  k={k}", flush=True)
            set_seed(1000 + seed)
            rng = np.random.default_rng(seed)
            m_used = []

            def selector(model, sel_index, n_sel, method=method, rng=rng, m_used=m_used):
                if model is None or method == "dyn_random":
                    return select_subset(Method("random"), args.budget, labels, dummy_rank, None, device,
                                         seed=int(rng.integers(1 << 31)))
                st = pool_stats(model, x_pool, y_pool, amp, want_features=proxy_feats is None)
                feats = proxy_feats if proxy_feats is not None else st["features"]
                if method == "dyn_fl":
                    return select_subset(Method("fl"), args.budget, labels, dummy_rank, feats, device)
                m = target_m(sel_index, n_sel, args.m_start, args.m_end)
                m_used.append(round(m, 4))
                rank = value_rank(labels, st["loss"])
                return select_subset(Method("combined", "mid", lam, m=m), args.budget, labels, rank, feats, device)

            _, info = train_dynamic(x_pool, y_pool, k, cfg, device, selector, args.reselect_every, eval_sets=evals)
            rec = {
                "run_key": key, "budget": args.budget, "method": method, "seed": seed,
                "reselect_every": args.reselect_every, "epochs": args.epochs, "batch_size": args.batch_size,
                "features": args.features if method != "dyn_random" else None,
                "lam": lam if method == "dyn_mid" else None,
                "m_schedule": m_used if method == "dyn_mid" else None,
                "n_selected": int(k), "width": args.width, "device": device_name(device),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **info,
            }
            write_json_atomic(out, rec)
            print(f"--> val {info['val_acc']:.4f}  test {info['test_acc']:.4f}  train {info['train_time_s'] / 60:.1f} min"
                  f"  selection {info['select_time_s']:.0f}s  distinct examples used {info['distinct_frac']:.0%}",
                  flush=True)
        finally:
            claim.release()
        n_done += 1
        if args.max_runs and n_done >= args.max_runs:
            return


if __name__ == "__main__":
    main()
