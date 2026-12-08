"""Section 3.5: EL2N difficulty scores (Paul, Ganguli, Dziugaite, 2021) for the selection pool.

EL2N(x, y) = || softmax(f(x)) - onehot(y) ||_2, measured early in training and averaged over a
few independently initialised models. Large = the model is still far from the label = hard.

Each of the `--runs` models follows the first `--epochs` epochs of the proxy's training recipe
(same LR schedule as a `--schedule-epochs` run, stopped early), then scores the whole pool with
one forward pass, without augmentation. Needs proxy.npz only for the pool split, so that the
scores line up with the proxy's features.

    python el2n.py --work-dir work                 # 3 runs x 10 epochs, about 6 min on a T4
    python el2n.py --work-dir work --runs 5 --epochs 20

Writes <work-dir>/proxy/el2n.npz (el2n: mean over runs, el2n_runs: one row per run) and
el2n_meta.json. `run.py --phase el2n` then uses the within-class EL2N rank instead of the
forgetting rank.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fcs.data import load_cifar10
from fcs.train import TrainConfig, pool_stats, train_model
from fcs.utils import device_name, get_device, set_seed, write_json_atomic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--runs", type=int, default=3, help="independent models to average over")
    ap.add_argument("--epochs", type=int, default=10, help="score the pool after this many epochs")
    ap.add_argument("--schedule-epochs", type=int, default=60,
                    help="length of the LR schedule the runs follow (the proxy's); they stop at --epochs")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width", type=int, default=64,
                    help="ResNet-18 base width. Leave at 64; smaller values are only for CPU pipeline checks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="overwrite an existing el2n.npz")
    args = ap.parse_args()

    out_dir = Path(args.work_dir) / "proxy"
    out_path = out_dir / "el2n.npz"
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to recompute.")
        return
    proxy_path = out_dir / "proxy.npz"
    if not proxy_path.exists():
        raise SystemExit(f"{proxy_path} not found. Run proxy.py first (el2n.py reuses its pool split).")
    z = np.load(proxy_path)
    pool_idx, val_idx = z["pool_idx"], z["val_idx"]

    device = get_device(args.device)
    print(f"device: {device_name(device)}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    data = load_cifar10(args.data_dir, device)
    pool_t = torch.from_numpy(pool_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    amp = device.type == "cuda"
    sched = max(args.schedule_epochs, args.epochs)
    cfg = TrainConfig(epochs=sched, stop_epoch=args.epochs, batch_size=args.batch_size, log_every=5,
                      width=args.width)

    scores, accs, t_train, t_score = [], [], 0.0, 0.0
    for r in range(args.runs):
        set_seed(100 + r)
        print(f"run {r + 1}/{args.runs}: {args.epochs} epochs of a {sched}-epoch schedule")
        model, info = train_model(x_pool, y_pool, cfg, device,
                                  eval_sets={"val": (data.x_train[val_t], data.y_train[val_t])})
        t0 = time.time()
        st = pool_stats(model, x_pool, y_pool, amp, want_features=False)
        t_score += time.time() - t0
        t_train += info["train_time_s"]
        scores.append(st["el2n"].astype(np.float32))
        accs.append(info["val_acc"])
        print(f"  val acc after {args.epochs} epochs: {info['val_acc']:.4f}   "
              f"pool acc {st['correct'].mean():.4f}   mean EL2N {st['el2n'].mean():.3f}")
        del model

    runs = np.stack(scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "el2n.tmp.npz"
    np.savez_compressed(tmp, pool_idx=pool_idx, labels=y_pool.cpu().numpy(), el2n=runs.mean(0), el2n_runs=runs)
    tmp.replace(out_path)
    # how much the runs agree with each other (mean pairwise Pearson correlation of the scores)
    agree = float(np.mean([np.corrcoef(runs[i], runs[j])[0, 1]
                           for i in range(len(runs)) for j in range(i + 1, len(runs))])) if len(runs) > 1 else None
    write_json_atomic(out_dir / "el2n_meta.json", {
        "device": device_name(device), "runs": args.runs, "epochs": args.epochs, "schedule_epochs": sched,
        "width": args.width, "pool_size": int(len(pool_idx)), "train_time_s": t_train,
        "score_time_s": t_score, "val_acc_per_run": accs, "run_agreement": agree,
    })
    print(f"saved {out_path}   total {(t_train + t_score) / 60:.1f} min"
          + (f"   agreement between runs: r = {agree:.2f}" if agree is not None else ""))


if __name__ == "__main__":
    main()
