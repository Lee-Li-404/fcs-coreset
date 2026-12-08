"""Training loops with AMP and cosine LR: fixed subset (optional forgetting-event tracking), and
re-selection of the subset during training (Section 3.4)."""
from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import augment, iterate_batches, normalize
from .model import ResNet18
from .utils import sync


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 256
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    warmup_epochs: float = 1.0
    amp: bool = True
    log_every: int = 10  # epochs
    width: int = 64      # ResNet-18 base width; 64 = standard. Smaller only for CPU pipeline checks.
    stop_epoch: int | None = None  # stop after this epoch while keeping the LR schedule of `epochs`
                                   # (used for EL2N, which is measured early in a normal run)


@dataclass
class ForgettingTracker:
    """Per-example forgetting statistics (Toneva et al., 2019).

    A forgetting event is a transition from correct to incorrect between two consecutive
    presentations of the same example during training. Uses the training forward pass,
    so it costs nothing extra.
    """

    n: int
    device: torch.device
    snapshot_epochs: tuple = (10,)
    # > 0: also keep every example's training loss of each epoch ([n_epochs, n], NaN where an
    # example was not drawn that epoch because of drop_last). Used for the loss-trajectory scores.
    n_epochs: int = 0
    prev_correct: torch.Tensor = field(init=False)
    ever_correct: torch.Tensor = field(init=False)
    forgets: torch.Tensor = field(init=False)
    loss_sum: torch.Tensor = field(init=False)
    seen: torch.Tensor = field(init=False)
    snapshots: dict = field(init=False, default_factory=dict)
    loss_epochs: torch.Tensor | None = field(init=False, default=None)
    _epoch: int = field(init=False, default=0)

    def __post_init__(self):
        d = self.device
        self.prev_correct = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.ever_correct = torch.zeros(self.n, dtype=torch.bool, device=d)
        self.forgets = torch.zeros(self.n, dtype=torch.int32, device=d)
        self.loss_sum = torch.zeros(self.n, dtype=torch.float32, device=d)
        self.seen = torch.zeros(self.n, dtype=torch.int32, device=d)
        if self.n_epochs > 0:
            self.loss_epochs = torch.full((self.n_epochs, self.n), float("nan"), dtype=torch.float16, device=d)

    @torch.no_grad()
    def update(self, pos: torch.Tensor, logits: torch.Tensor, y: torch.Tensor, losses: torch.Tensor):
        correct = logits.argmax(1) == y
        self.forgets[pos] += (self.prev_correct[pos] & ~correct).int()
        self.prev_correct[pos] = correct
        self.ever_correct[pos] |= correct
        self.loss_sum[pos] += losses.float()
        self.seen[pos] += 1
        if self.loss_epochs is not None and self._epoch < self.n_epochs:
            self.loss_epochs[self._epoch, pos] = losses.half()

    def state(self) -> dict:
        return {
            "forgets": self.forgets.cpu().numpy(),
            "never_learned": (~self.ever_correct).cpu().numpy(),
            "mean_loss": (self.loss_sum / self.seen.clamp(min=1)).cpu().numpy(),
        }

    def trajectory(self) -> np.ndarray | None:
        return None if self.loss_epochs is None else self.loss_epochs.cpu().numpy()

    def end_epoch(self, epoch: int):
        self._epoch += 1
        if epoch in self.snapshot_epochs:
            self.snapshots[epoch] = self.state()


def _autocast(amp: bool):
    return torch.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()


def _lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, amp: bool, bs: int = 1000) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        xb = normalize(x[i:i + bs]).contiguous(memory_format=torch.channels_last)
        with _autocast(amp):
            correct += (model(xb).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


@torch.no_grad()
def extract_features(model: nn.Module, x: torch.Tensor, amp: bool, bs: int = 1000) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = normalize(x[i:i + bs]).contiguous(memory_format=torch.channels_last)
        with _autocast(amp):
            out.append(model.features(xb).float().cpu())
    return torch.cat(out).numpy()


def _build(cfg: TrainConfig, device: torch.device, amp: bool):
    """Model, optimizer (no weight decay on BatchNorm and biases) and AMP scaler."""
    model = ResNet18(width=cfg.width).to(device).to(memory_format=torch.channels_last)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, momentum=cfg.momentum, nesterov=True,
    )
    scaler = torch.amp.GradScaler("cuda") if amp else None
    return model, opt, scaler


def _sgd_step(model, opt, scaler, amp: bool, xb_uint8: torch.Tensor, yb: torch.Tensor,
              wb: torch.Tensor | None = None):
    """One augmented SGD step; `wb` are optional per-example loss weights.
    Returns (detached logits, detached per-example losses, mean loss)."""
    xb = augment(normalize(xb_uint8)).contiguous(memory_format=torch.channels_last)
    with _autocast(amp):
        logits = model(xb)
        losses = F.cross_entropy(logits.float(), yb, reduction="none")
        loss = losses.mean() if wb is None else (losses * wb).sum() / wb.sum()
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        opt.step()
    return logits.detach(), losses.detach(), loss.item()


@torch.no_grad()
def pool_stats(model: nn.Module, x: torch.Tensor, y: torch.Tensor, amp: bool, bs: int = 1000,
               want_features: bool = True) -> dict:
    """One forward pass over (x, y) without augmentation, in eval mode. Returns numpy arrays:
    loss [n] (cross-entropy), el2n [n] (||softmax - onehot||_2), correct [n], features [n, d]."""
    model.eval()
    loss, el2n, correct, feats = [], [], [], []
    for i in range(0, len(x), bs):
        xb = normalize(x[i:i + bs]).contiguous(memory_format=torch.channels_last)
        yb = y[i:i + bs]
        # Always float32 here, whatever `amp` says: in half precision the logits of a barely
        # trained model can overflow, which turns the softmax, the loss and EL2N into NaN.
        with _autocast(False):
            f = model.features(xb)
            logits = model.linear(f).float()
        p = logits.softmax(1)
        loss.append(F.cross_entropy(logits, yb, reduction="none").cpu())
        el2n.append((p - F.one_hot(yb, p.shape[1]).float()).norm(dim=1).cpu())
        correct.append((logits.argmax(1) == yb).cpu())
        if want_features:
            feats.append(f.float().cpu())
    out = {"loss": torch.cat(loss).numpy(), "el2n": torch.cat(el2n).numpy(),
           "correct": torch.cat(correct).numpy()}
    if want_features:
        out["features"] = torch.cat(feats).numpy()
    return out


def train_model(
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
    eval_sets: dict | None = None,
    tracker: ForgettingTracker | None = None,
    verbose: bool = True,
    sample_weight: torch.Tensor | None = None,
):
    """Train ResNet-18 from scratch on (x, y), both already on `device`.

    `sample_weight` [n] (on `device`) weights each example's loss, e.g. CRAIG-style coverage weights.
    Returns (model, info) where info has per-split accuracies and wall-clock training time.
    """
    amp = cfg.amp and device.type == "cuda"
    model, opt, scaler = _build(cfg, device, amp)

    n = len(x)
    steps_per_epoch = max(1, n // cfg.batch_size) if n >= cfg.batch_size else 1
    total = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_epochs * steps_per_epoch)

    sync(device)
    t0 = time.time()
    step = 0
    last_epoch = min(cfg.stop_epoch or cfg.epochs, cfg.epochs)
    for epoch in range(1, last_epoch + 1):
        model.train()
        loss_acc, cnt = 0.0, 0
        for pos in iterate_batches(n, cfg.batch_size, device):
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, warmup, cfg.lr)
            logits, losses, loss = _sgd_step(model, opt, scaler, amp, x[pos], y[pos],
                                             None if sample_weight is None else sample_weight[pos])
            if tracker is not None:
                tracker.update(pos, logits, y[pos], losses)
            loss_acc += loss * len(pos)
            cnt += len(pos)
            step += 1
        if tracker is not None:
            tracker.end_epoch(epoch)
        if verbose and (epoch % cfg.log_every == 0 or epoch == last_epoch or epoch == 1):
            print(f"  epoch {epoch:4d}/{cfg.epochs}  loss {loss_acc / max(cnt, 1):.4f}  "
                  f"{time.time() - t0:7.1f}s", flush=True)
    sync(device)
    train_time = time.time() - t0

    info = {"train_time_s": train_time}
    for name, (xe, ye) in (eval_sets or {}).items():
        info[f"{name}_acc"] = evaluate(model, xe, ye, amp)
    return model, info


def train_dynamic(
    x_pool: torch.Tensor,
    y_pool: torch.Tensor,
    k: int,
    cfg: TrainConfig,
    device: torch.device,
    selector,
    reselect_every: int,
    eval_sets: dict | None = None,
    verbose: bool = True,
):
    """Train on a subset of k pool examples that is re-selected every `reselect_every` epochs.

    `selector(model, sel_index, n_selections)` returns the pool positions (numpy int64, length k)
    to train on until the next re-selection; it is called with model=None for the first subset.
    The number of SGD steps and the LR schedule are the same as for a fixed subset of size k, so
    only the examples change. Returns (model, info); info also has the selection overhead and the
    fraction of the pool that was used at least once.
    """
    amp = cfg.amp and device.type == "cuda"
    model, opt, scaler = _build(cfg, device, amp)
    steps_per_epoch = max(1, k // cfg.batch_size) if k >= cfg.batch_size else 1
    total = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_epochs * steps_per_epoch)
    n_sel = math.ceil(cfg.epochs / reselect_every)
    seen = np.zeros(len(x_pool), dtype=bool)

    sync(device)
    t0 = time.time()
    step, select_time, sel_index = 0, 0.0, 0
    x = y = None
    for epoch in range(1, cfg.epochs + 1):
        if (epoch - 1) % reselect_every == 0:
            sync(device)
            ts = time.time()
            pos = np.asarray(selector(model if sel_index > 0 else None, sel_index, n_sel))
            assert len(pos) == k, f"selector returned {len(pos)} examples, expected {k}"
            seen[pos] = True
            pos_t = torch.from_numpy(pos).to(device)
            x, y = x_pool[pos_t], y_pool[pos_t]
            sync(device)
            select_time += time.time() - ts
            sel_index += 1
        model.train()
        loss_acc, cnt = 0.0, 0
        for b in iterate_batches(k, cfg.batch_size, device):
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, warmup, cfg.lr)
            _, _, loss = _sgd_step(model, opt, scaler, amp, x[b], y[b])
            loss_acc += loss * len(b)
            cnt += len(b)
            step += 1
        if verbose and (epoch % cfg.log_every == 0 or epoch == cfg.epochs or epoch == 1):
            print(f"  epoch {epoch:4d}/{cfg.epochs}  loss {loss_acc / max(cnt, 1):.4f}  "
                  f"{time.time() - t0:7.1f}s  (selections so far: {sel_index})", flush=True)
    sync(device)
    total_time = time.time() - t0

    info = {"train_time_s": total_time - select_time, "select_time_s": select_time,
            "n_selections": sel_index, "distinct_frac": float(seen.mean())}
    for name, (xe, ye) in (eval_sets or {}).items():
        info[f"{name}_acc"] = evaluate(model, xe, ye, amp)
    return model, info
