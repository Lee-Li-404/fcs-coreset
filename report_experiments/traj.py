"""A second proxy run that keeps what the first one threw away: the per-epoch loss of every
example, and embeddings from more than one layer.

Same recipe as proxy.py (ResNet-18 on the selection pool, 60 epochs), with a different seed. Saves
<work-dir>/proxy/traj.npz:

  loss_traj     [E, n] float16   training loss of each example at its presentation in each epoch
                                 (NaN in the few epochs where the shuffled epoch dropped it)
  correct_traj  [E, n] uint8     1 / 0 = classified correctly or not at that presentation, 255 = dropped
  forgets, never, mean_loss      forgetting statistics of THIS run (to measure how stable they are)
  feat_l4       [n, 512] float16 penultimate-layer features after training (as in proxy.npz)
  feat_l3       [n, 256] float16 pooled output of the third stage after training
  logits        [n, 10]  float32 logits after training
  logits_early  [n, 10]  float32 logits after --early-epoch epochs (for the last-layer gradient
                                 softmax - onehot, measured when EL2N is measured)

Used by fcs/scores.py for trajectory-based difficulty scores (loss variance, detrended loss
variance, Dataset Cartography confidence / variability) and for the embedding ablation.

    python traj.py --work-dir work                # about 12 min on a T4
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root, for the fcs package

from fcs.data import load_cifar10, split_pool_val
from fcs.extra import TrajectoryTracker, pool_embed, train_proxy
from fcs.train import TrainConfig
from fcs.utils import device_name, get_device, set_seed, write_json_atomic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--early-epoch", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1, help="proxy.py uses 0; this is an independent run")
    ap.add_argument("--pool-per-class", type=int, default=None, help="shrink the pool (smoke tests only)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.work_dir) / "proxy"
    out_path = out_dir / "traj.npz"
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to recompute.")
        return
    device = get_device(args.device)
    print(f"device: {device_name(device)}")
    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    data = load_cifar10(args.data_dir, device)
    # The pool / validation split is a fixed function of the labels (seed 0), the same one proxy.py
    # uses; if proxy.npz is present we check that the two agree.
    pool_idx, val_idx = split_pool_val(data.y_train.cpu().numpy(), seed=0, pool_per_class=args.pool_per_class)
    proxy_path = out_dir / "proxy.npz"
    if proxy_path.exists():
        z = np.load(proxy_path)
        if not (np.array_equal(z["pool_idx"], pool_idx) and np.array_equal(z["val_idx"], val_idx)):
            raise SystemExit(f"{proxy_path} uses a different pool split")
        print("pool split matches proxy.npz")
    pool_t = torch.from_numpy(pool_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    print(f"pool {len(pool_idx)}  val {len(val_idx)}  test {len(data.y_test)}")

    early = min(args.early_epoch, args.epochs)
    tracker = TrajectoryTracker(len(pool_idx), device, args.epochs, snapshot_epochs=(early,))
    snap = {}

    def hook(epoch, model):
        if epoch == early:
            snap["early"] = pool_embed(model, x_pool)["logits"]

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, log_every=5, width=args.width)
    model, info = train_proxy(
        x_pool, y_pool, cfg, device, tracker,
        eval_sets={"val": (data.x_train[val_t], data.y_train[val_t]), "test": (data.x_test, data.y_test)},
        epoch_hook=hook,
    )
    t0 = time.time()
    emb = pool_embed(model, x_pool)
    feat_time = time.time() - t0

    full = tracker.state()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "traj.tmp.npz"
    np.savez_compressed(
        tmp,
        pool_idx=pool_idx, val_idx=val_idx, labels=y_pool.cpu().numpy(),
        loss_traj=tracker.loss_traj.cpu().numpy().astype(np.float16),
        correct_traj=tracker.correct_traj.cpu().numpy(),
        forgets=full["forgets"], never=full["never_learned"], mean_loss=full["mean_loss"],
        feat_l4=emb["feat_l4"].astype(np.float16), feat_l3=emb["feat_l3"].astype(np.float16),
        logits=emb["logits"].astype(np.float32), logits_early=snap["early"].astype(np.float32),
    )
    tmp.replace(out_path)
    seen = float((tracker.correct_traj != 255).float().mean())
    write_json_atomic(out_dir / "traj_meta.json", {
        "run_key": "traj_full_data", "device": device_name(device), "epochs": args.epochs,
        "early_epoch": early, "seed": args.seed, "pool_size": int(len(pool_idx)), "width": args.width,
        **info, "feature_time_s": feat_time, "seen_frac": seen,
        "zero_forget_frac": float((full["forgets"] == 0).mean()),
        "never_learned_frac": float(full["never_learned"].mean()),
    })
    print(f"val {info['val_acc']:.4f}  test {info['test_acc']:.4f}  train {info['train_time_s'] / 60:.1f} min")
    print(f"presentations recorded: {seen:.1%} of epochs x examples")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
