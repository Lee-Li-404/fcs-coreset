"""Extra experiments run after the presentation (resumable; one result file per run).

Two sources of scores and features:
  p1  proxy.npz, the original 60-epoch proxy (forgetting rank, penultimate features; EL2N if el2n.npz exists)
  p2  traj.npz, a second, independently seeded proxy run (traj.py) that also keeps per-epoch
      losses and embeddings from more than one layer

A run is identified by budget, method, difficulty score, embedding and seed:
  score  <src>-forg | p2-lossvar | p2-lossdt | p2-lossma | p2-meanloss | p2-variab | p2-dynunc | p1-el2n
  emb    <src>-l4 (penultimate, cosine) | p2-l3 (third stage, cosine) | p2-grad (softmax - onehot
         after 10 epochs, the last-layer gradient CRAIG uses, Euclidean)

Phases:
  rand    random subsets (independent of any proxy)
  main    the methods of the main table, re-selected with scores and features from --src
  scores  FL + mid bonus and the pre-filter with other difficulty scores (--scores)
  emb     FL and FL + mid bonus with other embeddings (--embs)
  sweep   difficulty windows (top-k at m = 0, .25, .5, .75, 1), FL and FL + mid bonus at any budget
  win     difficulty windows (top-k at --targets) ranked by other difficulty scores (--scores)
  lit     baselines from the literature: Moderate coreset, top-k by Dataset Cartography variability,
          CCS (--betas), D2 Pruning (--knn, --gammas)

    python xrun.py --phase main --budgets 0.1 --work-dir work
    python xrun.py --phase sweep --budgets 0.02 0.05 --seeds 0 1 2 --dry-run

Results: <work-dir>/results_x/<run_key>.json; subsets: <work-dir>/subsets_x/<subset_key>.npz.
Every finished run also prints one line starting with RESULT.
"""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root, for the fcs package

from fcs.data import load_cifar10, split_pool_val
from fcs.extra import XMethod, select_x
from fcs.scores import trajectory_scores
from fcs.select import Method, coverage_stats, forgetting_rank, value_rank
from fcs.train import TrainConfig, train_model
from fcs.utils import device_name, get_device, set_seed, sync, write_json_atomic

# (m, lambda, pre-filter direction) chosen on validation accuracy in the original study
CHOSEN = {0.1: dict(m=0.5, lam=0.02, pref="easy"), 0.3: dict(m=0.75, lam=0.01, pref="hard")}
MID_TARGETS = (0.25, 0.5, 0.75)


def lam_for(budget: float) -> float:
    """lambda of the mid bonus at a budget outside the original two: the value validation chose
    at the nearer original budget (0.02 at 10%, 0.01 at 30%)."""
    return 0.02 if budget <= 0.15 else 0.01


@dataclass(frozen=True)
class XRun:
    budget: float
    method: object          # fcs.select.Method or fcs.extra.XMethod
    seed: int
    score: str = ""         # "" for methods that use no difficulty score
    emb: str = ""           # "" for methods that use no embedding
    weighted: bool = False  # CRAIG-style weighted loss: each selected example counts for the pool examples nearest to it

    @property
    def subset_key(self) -> str:
        k = f"b{self.budget:g}_{self.method.key}"
        if self.score or self.emb:
            k += f"__{self.score or 'none'}__{self.emb or 'none'}"
        if not self.method.deterministic:
            k += f"_s{self.seed}"
        return k

    @property
    def run_key(self) -> str:
        k = f"b{self.budget:g}_{self.method.key}"
        if self.score or self.emb:
            k += f"__{self.score or 'none'}__{self.emb or 'none'}"
        return k + ("_w" if self.weighted else "") + f"_s{self.seed}"

    @property
    def metric(self) -> str:
        return "l2" if self.emb.endswith("grad") else "cos"


def needs(method) -> tuple[bool, bool]:
    """(uses a difficulty score, uses an embedding)."""
    n = method.name
    if n in ("random", "full"):
        return False, False
    if n == "topk":
        return True, False
    if n == "fl":
        return False, True
    if n == "moderate":
        return False, True
    if n == "ccs":
        return True, False
    return True, True  # combined, prefilter, d2


def mk(budget, method, seed, score, emb) -> XRun:
    s, e = needs(method)
    return XRun(budget, method, seed, score if s else "", emb if e else "")


def cover_weights(pos, labels, features, device, metric: str) -> np.ndarray:
    """CRAIG-style weights (Mirzasoleiman et al., 2020): for each selected example, the number of
    same-class pool examples whose nearest selected example it is, in the embedding and with the
    similarity that selected the subset. Aligned to pos, scaled to mean 1."""
    if metric != "l2":
        return coverage_stats(pos, labels, features, device)[1]
    pos = np.asarray(pos)
    w = np.zeros(len(pos), dtype=np.float64)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        sel = np.flatnonzero(labels[pos] == c)
        if len(sel) == 0:
            continue
        f = torch.from_numpy(features[idx]).to(device).float()
        fs = torch.from_numpy(features[pos[sel]]).to(device).float()
        arg = torch.cdist(f, fs).argmin(1)
        w[sel] = torch.bincount(arg, minlength=len(sel)).float().cpu().numpy()
    return w / w.mean()


# ------------------------------------------------------------------ sources

def load_sources(work: Path, data_labels: np.ndarray) -> dict:
    """Ranks, raw scores and embeddings from whichever proxy files exist."""
    pool_idx, val_idx = split_pool_val(data_labels, seed=0)
    d = {"pool_idx": pool_idx, "val_idx": val_idx, "labels": data_labels[pool_idx],
         "rank": {}, "raw": {}, "feat": {}}
    labels = d["labels"]

    def counts(forgets, never):
        c = forgets.astype(np.float64).copy()
        c[never] = c.max() + 1
        return c

    p1 = work / "proxy" / "proxy.npz"
    if p1.exists():
        z = np.load(p1)
        assert np.array_equal(z["pool_idx"], pool_idx), "proxy.npz uses a different pool split"
        d["rank"]["p1-forg"] = forgetting_rank(labels, z["forgets_full"], z["never_full"], z["loss_full"])
        d["raw"]["p1-forg"] = counts(z["forgets_full"], z["never_full"])
        d["feat"]["p1-l4"] = z["features"].astype(np.float32)
        pe = work / "proxy" / "el2n.npz"
        if pe.exists():
            ze = np.load(pe)
            d["rank"]["p1-el2n"] = value_rank(labels, ze["el2n"])
            d["raw"]["p1-el2n"] = ze["el2n"].astype(np.float64)
    p2 = work / "proxy" / "traj.npz"
    if p2.exists():
        z = np.load(p2)
        assert np.array_equal(z["pool_idx"], pool_idx), "traj.npz uses a different pool split"
        d["rank"]["p2-forg"] = forgetting_rank(labels, z["forgets"], z["never"], z["mean_loss"])
        d["raw"]["p2-forg"] = counts(z["forgets"], z["never"])
        sc = trajectory_scores(z["loss_traj"].astype(np.float32))
        for name, key in (("lossvar", "loss_var"), ("lossdt", "loss_var_dt"), ("lossma", "loss_var_ma"),
                          ("meanloss", "mean_loss"), ("variab", "variability"), ("dynunc", "dyn_unc"),
                          ("unconf", "unconfidence")):
            d["rank"][f"p2-{name}"] = value_rank(labels, sc[key])
            d["raw"][f"p2-{name}"] = sc[key]
        d["feat"]["p2-l4"] = z["feat_l4"].astype(np.float32)
        d["feat"]["p2-l3"] = z["feat_l3"].astype(np.float32)
        lg = torch.from_numpy(z["logits_early"].astype(np.float32))
        p = lg.softmax(1)
        p[torch.arange(len(p)), torch.from_numpy(labels)] -= 1.0   # softmax - onehot
        d["feat"]["p2-grad"] = p.numpy()
    return d


# ------------------------------------------------------------------ phases

def phase_runs(args) -> list[XRun]:
    src = args.src
    forg, l4 = f"{src}-forg", f"{src}-l4"
    out = []
    for b in args.budgets:
        ch = CHOSEN.get(b, dict(m=0.5, lam=lam_for(b), pref="easy"))
        mid = Method("combined", "mid", ch["lam"], m=ch["m"])
        pref = Method("prefilter", ch["pref"])
        if args.phase == "rand":
            out += [mk(b, Method("random"), s, "", "") for s in args.seeds]
        elif args.phase == "main":
            ms = [Method("fl"), Method("topk", "mid", m=ch["m"]), mid, pref,
                  Method("topk", "easy"), Method("topk", "hard")]
            out += [mk(b, m, s, forg, l4) for m in ms for s in args.seeds]
        elif args.phase == "win":
            for sc in args.scores:
                out += [mk(b, Method("topk", "mid", m=m), s, f"p2-{sc}", "") for m in args.targets for s in args.seeds]
        elif args.phase == "scores":
            if args.m is not None:   # another target for the bonus (the pre-filter is left out)
                mid = Method("combined", "mid", ch["lam"], m=args.m)
                for sc in args.scores:
                    out += [mk(b, mid, s, f"p2-{sc}", "p2-l4") for s in args.seeds]
                continue
            for sc in args.scores:
                out += [mk(b, m, s, f"p2-{sc}", "p2-l4") for m in (mid, pref) for s in args.seeds]
        elif args.phase == "emb" and args.weighted:
            out += [XRun(b, Method("fl"), s, "", f"p2-{e}", weighted=True) for e in args.embs for s in args.seeds]
        elif args.phase == "emb":
            for e in args.embs:
                out += [mk(b, m, s, "p2-forg", f"p2-{e}") for m in (Method("fl"), mid) for s in args.seeds]
        elif args.phase == "sweep":
            lam = lam_for(b)
            ms = [Method("topk", "easy")] + [Method("topk", "mid", m=m) for m in MID_TARGETS]
            ms += [Method("topk", "hard"), Method("fl")]
            ms += [Method("combined", "mid", lam, m=m) for m in MID_TARGETS]
            out += [mk(b, m, s, forg, l4) for m in ms for s in args.seeds]
        elif args.phase == "lit":
            ms = []
            if "moderate" in args.lit:
                ms.append((XMethod("moderate"), forg, l4))
            if "ambig" in args.lit:
                ms.append((Method("topk", "hard"), "p2-variab", ""))
            if "ccs" in args.lit:
                ms += [(XMethod("ccs", beta=bt), forg, l4) for bt in args.betas]
            if "d2" in args.lit:
                ms += [(XMethod("d2", knn=args.knn, gamma=g), forg, l4) for g in args.gammas]
            if "d2c" in args.lit:
                ms += [(XMethod("d2c", beta=bt, knn=args.knn, gamma=g), forg, l4) for bt in args.betas for g in args.gammas]
            out += [mk(b, m, s, sc, e) for m, sc, e in ms for s in args.seeds]
    return list({r.run_key: r for r in out}.values())


def subset_stats(pos, src: dict, r: XRun, device) -> dict:
    """What the selected subset looks like: difficulty, class balance, coverage."""
    labels = src["labels"]
    st = {}
    cnt = np.bincount(labels[pos], minlength=10)
    st["class_min"], st["class_max"] = int(cnt.min()), int(cnt.max())
    for name in ("p1-forg", "p2-forg"):
        if name in src["rank"]:
            rk = src["rank"][name][pos]
            st[f"rank_mean_{name}"] = float(rk.mean())
            st[f"rank_hist_{name}"] = np.histogram(rk, bins=10, range=(0, 1))[0].tolist()
    for name in ("p1-l4", "p2-l4"):
        if name in src["feat"]:
            st[f"fl_{name}"] = coverage_stats(pos, labels, src["feat"][name], device)[0]
    return st


def get_subset(r, src, work, device):
    """Positions, selection time, statistics and (for weighted runs) loss weights of the subset of a run.

    Everything is cached in <work>/subsets_x, so a run can be trained later on a machine that no
    longer has the proxy files (xpack.py moves the cache)."""
    sub = work / "subsets_x" / f"{r.subset_key}.npz"
    labels = src["labels"]
    z = np.load(sub) if sub.exists() else None
    if z is not None and "stats" in z.files:
        pos, sel_time, stats = z["pos"], float(z["select_time_s"]), json.loads(str(z["stats"]))
    else:
        if z is not None:
            pos, sel_time = z["pos"], float(z["select_time_s"])
        else:
            for kind, name in (("rank", r.score), ("feat", r.emb)):
                if name and name not in src[kind]:
                    raise SystemExit(f"{r.run_key} needs {name}, which is not available in {work}/proxy")
            sync(device)
            t0 = time.time()
            pos = select_x(r.method, r.budget, labels, src["rank"].get(r.score, np.zeros(len(labels))),
                           src["feat"].get(r.emb), device, seed=r.seed, metric=r.metric,
                           raw=src["raw"].get(r.score))
            sync(device)
            sel_time = time.time() - t0
        stats = subset_stats(pos, src, r, device)
        sub.parent.mkdir(parents=True, exist_ok=True)
        tmp = sub.with_name(sub.stem + ".tmp.npz")
        np.savez(tmp, pos=pos, select_time_s=sel_time, stats=json.dumps(stats))
        tmp.replace(sub)
    w = None
    if r.weighted:
        wf = work / "subsets_x" / f"{r.subset_key}__w.npy"
        if wf.exists():
            w = np.load(wf)
        else:
            if r.emb not in src["feat"]:
                raise SystemExit(f"{r.run_key} needs {r.emb} for its weights, which is not available in {work}/proxy")
            w = cover_weights(pos, labels, src["feat"][r.emb], device, r.metric)
            np.save(wf, w)
    return pos, sel_time, stats, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["rand", "main", "scores", "emb", "sweep", "win", "lit"])
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--src", default="p2", choices=["p1", "p2"])
    ap.add_argument("--scores", nargs="+", default=["lossvar", "lossdt"])
    ap.add_argument("--embs", nargs="+", default=["l3", "grad"])
    ap.add_argument("--weighted", action="store_true",
                    help="phase emb: FL only, trained with CRAIG-style coverage weights")
    ap.add_argument("--targets", type=float, nargs="+", default=list(MID_TARGETS))
    ap.add_argument("--m", type=float, default=None, help="phase scores: bonus target instead of the chosen one")
    ap.add_argument("--lit", nargs="+", default=["moderate", "ambig", "ccs", "d2"])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--knn", type=int, default=2)
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", nargs="+", default=None,
                    help="keep only the runs whose method key contains one of these strings")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None,
                    help="do not start another run once this many seconds have passed")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--select-only", action="store_true",
                    help="compute and cache the subsets of the phase (with their statistics); train nothing")
    args = ap.parse_args()

    work = Path(args.work_dir)
    res_dir = work / "results_x"
    runs = phase_runs(args)
    if args.only:
        runs = [r for r in runs if any(o in r.method.key for o in args.only)]
    todo = [r for r in runs if not (res_dir / f"{r.run_key}.json").exists()]
    print(f"phase {args.phase}: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to do", flush=True)
    if args.dry_run:
        for r in todo:
            print("  ", r.run_key)
        return
    if args.select_only:
        device = get_device(args.device)
        data = load_cifar10(args.data_dir, device)
        src = load_sources(work, data.y_train.cpu().numpy())
        seen = set()
        for r in runs:
            key = r.subset_key + ("__w" if r.weighted else "")
            if key in seen:
                continue
            seen.add(key)
            pos, sel_time, _, _ = get_subset(r, src, work, device)
            print(f"SUBSET {key}  n={len(pos)}  selection {sel_time:.1f}s", flush=True)
        print("LEFT 0")
        return
    if not todo:
        print("LEFT 0")
        return

    t_start = time.time()
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device: {device_name(device)}")
    data = load_cifar10(args.data_dir, device)
    labels_all = data.y_train.cpu().numpy()
    src = load_sources(work, labels_all)
    pool_t = torch.from_numpy(src["pool_idx"]).to(device)
    val_t = torch.from_numpy(src["val_idx"]).to(device)
    x_pool, y_pool = data.x_train[pool_t], data.y_train[pool_t]
    evals = {"val": (data.x_train[val_t], data.y_train[val_t]), "test": (data.x_test, data.y_test)}
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, log_every=max(1, args.epochs // 4),
                      width=args.width)
    labels = src["labels"]
    zero = np.zeros(len(labels))

    n_done = 0
    for r in todo:
        out = res_dir / f"{r.run_key}.json"
        if out.exists():
            continue
        if args.time_budget is not None and time.time() - t_start > args.time_budget:
            break
        pos, sel_time, stats, w = get_subset(r, src, work, device)
        print(f"\n=== {r.run_key}  n={len(pos)}  selection {sel_time:.1f}s", flush=True)
        set_seed(1000 + r.seed)
        pos_t = torch.from_numpy(pos).to(device)
        sw, wstat = None, {}
        if r.weighted:
            sw = torch.from_numpy(w.astype(np.float32)).to(device)
            wstat = {"w_min": float(w.min()), "w_median": float(np.median(w)), "w_max": float(w.max()),
                     "w_top1pct_share": float(np.sort(w)[-max(1, len(w) // 100):].sum() / w.sum())}
            print(f"    coverage weights: min {w.min():.2f}  median {np.median(w):.2f}  max {w.max():.2f}", flush=True)
        _, info = train_model(x_pool[pos_t], y_pool[pos_t], cfg, device, eval_sets=evals, sample_weight=sw)
        m = r.method
        rec = {
            "run_key": r.run_key, "budget": r.budget, "method": m.name, "method_key": m.key,
            "direction": getattr(m, "direction", ""), "lam": getattr(m, "lam", 0.0),
            "m": m.m if getattr(m, "direction", "") == "mid" else None,
            "keep": m.keep if m.name == "prefilter" else None,
            "beta": getattr(m, "beta", None), "knn": getattr(m, "knn", None), "gamma": getattr(m, "gamma", None),
            "score": r.score, "emb": r.emb, "metric": r.metric if r.emb else None, "seed": r.seed,
            "weighted": r.weighted, **wstat,
            "n_selected": int(len(pos)), "select_time_s": sel_time, "epochs": args.epochs,
            "batch_size": args.batch_size, "width": args.width, "device": device_name(device),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **info, **stats,
        }
        write_json_atomic(out, rec)
        print("RESULT " + json.dumps(rec, separators=(",", ":")), flush=True)
        n_done += 1
        if args.max_runs and n_done >= args.max_runs:
            break
    print("LEFT", sum(not (res_dir / f"{r.run_key}.json").exists() for r in runs))


if __name__ == "__main__":
    main()
