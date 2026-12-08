"""CIFAR-10 held entirely on the GPU, with augmentation done on GPU tensors.

Keeping the data on the device avoids DataLoader worker processes, which are slow on
Colab's 2 CPU cores.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
NUM_CLASSES = 10


@dataclass
class Cifar:
    x_train: torch.Tensor  # uint8 [50000, 3, 32, 32] on device
    y_train: torch.Tensor  # int64 [50000] on device
    x_test: torch.Tensor
    y_test: torch.Tensor


def load_cifar10(data_dir: str, device: torch.device) -> Cifar:
    from torchvision.datasets import CIFAR10

    tr = CIFAR10(data_dir, train=True, download=True)
    te = CIFAR10(data_dir, train=False, download=True)

    def to_t(ds):
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x.to(device), y.to(device)

    x_tr, y_tr = to_t(tr)
    x_te, y_te = to_t(te)
    return Cifar(x_tr, y_tr, x_te, y_te)


def split_pool_val(labels: np.ndarray, val_per_class: int = 500, seed: int = 0,
                   pool_per_class: int | None = None):
    """Stratified split of the 50k training set into a selection pool and a validation set.

    Returns (pool_idx, val_idx) as sorted int64 numpy arrays of indices into the training set.
    `pool_per_class` shrinks the pool for quick smoke tests.
    """
    rng = np.random.default_rng(seed)
    pool, val = [], []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val.append(idx[:val_per_class])
        rest = idx[val_per_class:]
        if pool_per_class is not None:
            rest = rest[:pool_per_class]
        pool.append(rest)
    return np.sort(np.concatenate(pool)), np.sort(np.concatenate(val))


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.float().div_(255)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random crop with zero padding plus horizontal flip, per sample, on a float batch."""
    b, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    rows = (dy[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (dx[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
    bidx = torch.arange(b, device=x.device)[:, None, None, None]
    cidx = torch.arange(3, device=x.device)[None, :, None, None]
    out = xp[bidx, cidx, rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    out = torch.where(flip[:, None, None, None], out.flip(3), out)
    return out


def iterate_batches(n: int, batch_size: int, device: torch.device, drop_last: bool = True):
    """Yield index tensors (positions 0..n-1) for one shuffled epoch."""
    perm = torch.randperm(n, device=device)
    stop = (n // batch_size) * batch_size if (drop_last and n >= batch_size) else n
    for i in range(0, stop, batch_size):
        yield perm[i:i + batch_size]
