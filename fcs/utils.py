import json
import os
import random
import socket
import threading
import time
from pathlib import Path

import numpy as np
import torch


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


class Claim:
    """A marker file so two machines sharing a results folder don't run the same config.

    While a run is going, a background thread touches the file every `heartbeat_s` seconds. A
    claim not touched for `timeout_h` hours belongs to a process that died (e.g. a Colab
    disconnect) and is taken over, so an interrupted run restarts on the next launch.
    """

    def __init__(self, path: Path, timeout_h: float, heartbeat_s: float = 60.0):
        self.path = path
        self.timeout_s = timeout_h * 3600
        self.heartbeat_s = heartbeat_s
        self._stop = threading.Event()
        self._thread = None

    def try_acquire(self) -> bool:
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age < self.timeout_s:
                return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{socket.gethostname()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return True

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
