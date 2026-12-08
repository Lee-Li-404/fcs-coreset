"""Step 0: train the proxy ResNet-18 on the selection pool, record forgetting, export features.

Run once. Everything later reads <work-dir>/proxy/proxy.npz.

    python proxy.py --work-dir work
    python proxy.py --work-dir work --epochs 10 --tag e10   # short proxy -> proxy/proxy_e10.npz
    python proxy.py --work-dir work --epochs 20 --tag e20   # short proxy -> proxy/proxy_e20.npz
    python proxy.py --work-dir work --tag traj               # only if proxy.npz predates loss_traj:
                                                             # a second 60-epoch run for the trajectory
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fcs.data import load_cifar10, split_pool_val
from fcs.train import ForgettingTracker, TrainConfig, extract_features, train_model
from fcs.utils import device_name, get_device, set_seed, write_json_atomic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--early-epoch", type=int, default=10, help="also save scores counted up to this epoch")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width", type=int, default=64,
                    help="ResNet-18 base width. Leave at 64; smaller values are only for CPU pipeline checks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-per-class", type=int, default=None, help="shrink the pool (smoke tests only)")
    ap.add_argument("--tag", default="", help="save as proxy_<tag>.npz (e.g. a short cheap proxy)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing proxy.npz")
    args = ap.parse_args()

    out_dir = Path(args.work_dir) / "proxy"
    name = f"proxy_{args.tag}" if args.tag else "proxy"
    out_path = out_dir / f"{name}.npz"
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to recompute.")
        return

    device = get_device(args.device)
    print(f"device: {device_name(device)}")
    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data = load_cifar10(args.data_dir, device)
    labels_all = data.y_train.cpu().numpy()
    pool_idx, val_idx = split_pool_val(labels_all, seed=0, pool_per_class=args.pool_per_class)
    pool_t = torch.from_numpy(pool_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    print(f"pool {len(pool_idx)}  val {len(val_idx)}  test {len(data.y_test)}")

    early = min(args.early_epoch, args.epochs)
    tracker = ForgettingTracker(len(pool_idx), device, snapshot_epochs=(early,), n_epochs=args.epochs)
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, log_every=5, width=args.width)
    model, info = train_model(
        x_pool, y_pool, cfg, device,
        eval_sets={"val": (data.x_train[val_t], data.y_train[val_t]), "test": (data.x_test, data.y_test)},
        tracker=tracker,
    )
    t0 = time.time()
    feats = extract_features(model, x_pool, amp=device.type == "cuda")
    feat_time = time.time() - t0

    full = tracker.state()
    early_s = tracker.snapshots[early]
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{name}.tmp.npz"  # write then rename, so a disconnect never leaves a half file
    np.savez_compressed(
        tmp,
        pool_idx=pool_idx, val_idx=val_idx, labels=y_pool.cpu().numpy(),
        features=feats.astype(np.float16),
        forgets_full=full["forgets"], never_full=full["never_learned"], loss_full=full["mean_loss"],
        forgets_early=early_s["forgets"], never_early=early_s["never_learned"], loss_early=early_s["mean_loss"],
        loss_traj=tracker.trajectory(),  # [epochs, n] float16 training loss per epoch (loss-trajectory scores)
    )
    tmp.replace(out_path)
    meta = {
        "run_key": f"{name}_full_data", "device": device_name(device), "epochs": args.epochs,
        "early_epoch": early, "pool_size": len(pool_idx), "width": args.width, **info,
        "feature_time_s": feat_time,
        "zero_forget_frac": float((full["forgets"] == 0).mean()),
        "never_learned_frac": float(full["never_learned"].mean()),
    }
    write_json_atomic(out_dir / f"{name}_meta.json", meta)
    print(f"val {info['val_acc']:.4f}  test {info['test_acc']:.4f}  train {info['train_time_s'] / 60:.1f} min")
    print(f"zero-forgetting examples: {meta['zero_forget_frac']:.1%}  never learned: {meta['never_learned_frac']:.1%}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
