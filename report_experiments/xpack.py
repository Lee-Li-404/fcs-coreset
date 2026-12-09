"""Move the cached subsets of a work folder between machines as one line of text.

    python xpack.py export --work-dir W [--out FILE]    prints "PACK <base64>", or writes the base64 to FILE
    python xpack.py import --work-dir W --file FILE     FILE holds the base64 text (with or without "PACK ")

A subset is stored as a bit mask over the selection pool, so the pack is a few kilobytes per subset.
It lets the runs of xrun.py be trained on a machine that does not have the proxy files any more.
"""
import argparse
import base64
import json
import struct
import zlib
from pathlib import Path

import numpy as np

N_POOL = 45000
N_BYTES = (N_POOL + 7) // 8


def export(work: Path) -> tuple[str, int]:
    d = work / "subsets_x"
    head, blobs = [], []
    for f in sorted(d.glob("*.npz")):
        z = np.load(f)
        pos = z["pos"]
        assert np.all(np.diff(pos) > 0), f"{f.name}: positions are not sorted"
        mask = np.zeros(N_POOL, dtype=bool)
        mask[pos] = True
        e = {"key": f.stem, "t": float(z["select_time_s"]),
             "stats": json.loads(str(z["stats"])) if "stats" in z.files else None}
        blob = np.packbits(mask).tobytes()
        wf = d / (f.stem + "__w.npy")
        if wf.exists():
            w = np.load(wf).astype(np.float32)
            assert len(w) == len(pos)
            e["w"] = len(w)
            blob += w.tobytes()
        e["n"] = len(blob)
        head.append(e)
        blobs.append(blob)
    h = json.dumps(head, separators=(",", ":")).encode()
    raw = struct.pack("<I", len(h)) + h + b"".join(blobs)
    return base64.b64encode(zlib.compress(raw, 9)).decode(), len(head)


def unpack(work: Path, text: str) -> int:
    text = text.strip()
    if text.startswith("PACK "):
        text = text[5:]
    raw = zlib.decompress(base64.b64decode(text))
    (n,) = struct.unpack("<I", raw[:4])
    head = json.loads(raw[4:4 + n])
    off = 4 + n
    d = work / "subsets_x"
    d.mkdir(parents=True, exist_ok=True)
    for e in head:
        blob = raw[off:off + e["n"]]
        off += e["n"]
        mask = np.unpackbits(np.frombuffer(blob[:N_BYTES], dtype=np.uint8))[:N_POOL].astype(bool)
        kw = {"pos": np.flatnonzero(mask), "select_time_s": e["t"]}
        if e["stats"] is not None:
            kw["stats"] = json.dumps(e["stats"])
        np.savez(d / (e["key"] + ".npz"), **kw)
        if e.get("w"):
            np.save(d / (e["key"] + "__w.npy"), np.frombuffer(blob[N_BYTES:], dtype=np.float32).astype(np.float64))
    return len(head)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import"])
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--file", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    work = Path(args.work_dir)
    if args.cmd == "export":
        text, k = export(work)
        if args.out:
            Path(args.out).write_text(text)
            print(f"{k} subsets, {len(text)} characters -> {args.out}")
        else:
            print("PACK " + text)
    else:
        print(unpack(work, Path(args.file).read_text()), "subsets written to", work / "subsets_x")
