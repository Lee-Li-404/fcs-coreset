"""Numbers behind the figures of the extra experiments. No training; prints compact bundles.

  --part scores   how the difficulty scores relate to each other (needs proxy/traj.npz)
  --part subsets  what the selected subsets look like and where FL and FL + mid bonus differ
                  (needs proxy/traj.npz and the subsets of xrun.py --phase main)

Each bundle is one line: BUNDLE <name> <base64 of zlib-compressed JSON>, and is also written to
<work-dir>/analysis_x/<name>.json.
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root, for the fcs package

from fcs.data import load_cifar10
from fcs.scores import forgetting_counts, spearman_within_class, trajectory_scores
from fcs.select import Method, coverage_stats, forgetting_rank, select_subset, value_rank
from fcs.utils import get_device
from xrun import load_sources


def emit(work: Path, name: str, obj) -> None:
    out = work / "analysis_x"
    out.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, separators=(",", ":"))
    (out / f"{name}.json").write_text(txt)
    print(f"BUNDLE {name} " + base64.b64encode(zlib.compress(txt.encode(), 9)).decode(), flush=True)


def r4(a) -> list:
    """Round to 4 significant digits for a compact JSON list; NaN becomes None."""
    a = np.asarray(a, dtype=np.float64)
    out = []
    for v in a.ravel().tolist():
        out.append(None if v != v else float(f"{v:.4g}"))
    return out


def part_scores(work: Path) -> None:
    z = np.load(work / "proxy" / "traj.npz")
    labels = z["labels"]
    L = z["loss_traj"].astype(np.float32)
    sc = trajectory_scores(L)
    forg = z["forgets"].astype(np.float64)
    forg_never = forg.copy()
    forg_never[z["never"]] = forg.max() + 1
    rank_forg = forgetting_rank(labels, z["forgets"], z["never"], z["mean_loss"])
    fe, ne = forgetting_counts(z["correct_traj"][:10])
    early = fe.astype(np.float64)
    early[ne] = early.max() + 1
    p = torch.from_numpy(z["logits_early"].astype(np.float32)).softmax(1)
    p[torch.arange(len(p)), torch.from_numpy(labels)] -= 1.0
    el2n = p.norm(dim=1).numpy().astype(np.float64)

    scores = {"forgetting": forg_never, "forgetting_first10": early, "el2n_ep10": el2n,
              "mean_loss": sc["mean_loss"], "loss_var": sc["loss_var"], "loss_var_dt": sc["loss_var_dt"],
              "loss_var_ma": sc["loss_var_ma"], "unconfidence": sc["unconfidence"],
              "variability": sc["variability"], "dyn_unc": sc["dyn_unc"]}
    p1 = work / "proxy" / "proxy.npz"
    if p1.exists():
        z1 = np.load(p1)
        f1 = z1["forgets_full"].astype(np.float64)
        f1[z1["never_full"]] = f1.max() + 1
        scores["forgetting_proxy1"] = f1
    names = list(scores)
    corr = [[round(spearman_within_class(scores[a], scores[b], labels), 4) for b in names] for a in names]

    out = {"names": names, "spearman": corr, "n": int(len(labels)),
           "meta": json.loads((work / "proxy" / "traj_meta.json").read_text())}

    # distribution of the forgetting count, and the spread of the other scores inside each count
    qs = (5, 25, 50, 75, 95)
    by_count = []
    for c in range(0, 13):
        idx = np.flatnonzero((forg == c) & ~z["never"]) if c < 12 else np.flatnonzero((forg >= 12) & ~z["never"])
        row = {"count": c, "n": int(len(idx))}
        if len(idx) >= 20:
            for k in ("mean_loss", "loss_var", "loss_var_dt", "variability"):
                row[k] = r4(np.percentile(sc[k][idx], qs))
        by_count.append(row)
    out["by_count"] = by_count
    out["never_learned"] = int(z["never"].sum())

    # profile of every score along the forgetting rank (20 bins): mean within-class rank
    ranks = {k: value_rank(labels, v) for k, v in scores.items()}
    bins = np.minimum((rank_forg * 20).astype(int), 19)
    out["profile"] = {k: r4([ranks[k][bins == b].mean() for b in range(20)]) for k in names}
    # 2-d histograms of ranks (30 x 30)
    def h2(a, b):
        return np.histogram2d(a, b, bins=30, range=[[0, 1], [0, 1]])[0].astype(int).tolist()
    out["hist2d"] = {"forgetting|loss_var": h2(rank_forg, ranks["loss_var"]),
                     "forgetting|loss_var_dt": h2(rank_forg, ranks["loss_var_dt"]),
                     "forgetting|variability": h2(rank_forg, ranks["variability"]),
                     "loss_var|loss_var_dt": h2(ranks["loss_var"], ranks["loss_var_dt"])}
    # mean loss trajectory of five difficulty groups (quintiles of the forgetting rank)
    M = np.isfinite(L)
    Lz = np.where(M, L, 0.0)
    qb = np.minimum((rank_forg * 5).astype(int), 4)
    out["mean_traj"] = [r4(Lz[:, qb == q].sum(1) / np.maximum(M[:, qb == q].sum(1), 1)) for q in range(5)]
    # same forgetting count, different trajectories: a calm and a turbulent example per count
    rng = np.random.default_rng(0)
    ex = []
    for c in (0, 1, 2, 4):
        idx = np.flatnonzero((forg == c) & ~z["never"])
        if len(idx) < 50:
            continue
        v = sc["loss_var_dt"][idx]
        order = idx[np.argsort(v)]
        for tag, lo, hi in (("calm", 0.05, 0.15), ("turbulent", 0.97, 0.995)):
            cand = order[int(lo * len(order)): max(int(hi * len(order)), int(lo * len(order)) + 1)]
            for j in rng.choice(cand, size=min(3, len(cand)), replace=False):
                ex.append({"count": c, "tag": tag, "pos": int(j), "train_idx": int(z["pool_idx"][j]),
                           "label": int(labels[j]), "loss": r4(L[:, j]),
                           "loss_var": float(sc["loss_var"][j]), "loss_var_dt": float(sc["loss_var_dt"][j]),
                           "mean_loss": float(sc["mean_loss"][j]), "variability": float(sc["variability"][j])})
    out["examples"] = ex
    # how many zero-forgetting examples there are, and how the detrended variance splits them
    zero = (forg == 0) & ~z["never"]
    out["zero_forget"] = {"n": int(zero.sum()),
                          "loss_var_dt_rank_quantiles": r4(np.percentile(ranks["loss_var_dt"][zero], qs)),
                          "variability_rank_quantiles": r4(np.percentile(ranks["variability"][zero], qs))}
    emit(work, "scores", out)


def part_subsets(work: Path, data_dir: str, src_name: str) -> None:
    device = get_device("auto")
    data = load_cifar10(data_dir, device)
    src = load_sources(work, data.y_train.cpu().numpy())
    labels, pool_idx = src["labels"], src["pool_idx"]
    rank = src["rank"][f"{src_name}-forg"]
    feats = src["feat"][f"{src_name}-l4"]
    zn = F.normalize(torch.from_numpy(feats).to(device).float(), dim=1)
    cent = torch.stack([F.normalize(zn[torch.from_numpy(labels == c).to(device)].mean(0), dim=0) for c in range(10)])
    typ = (zn * cent[torch.from_numpy(labels).to(device)]).sum(1).cpu().numpy()   # cosine to the class centroid

    def nn_sim(pos):
        """Mean cosine similarity of a selected example to its nearest selected neighbour (same class)."""
        vals = []
        for c in range(10):
            p = pos[labels[pos] == c]
            if len(p) < 2:
                continue
            s = zn[torch.from_numpy(p).to(device)]
            sim = s @ s.T
            sim.fill_diagonal_(-2)
            vals.append(sim.max(1).values.mean().item())
        return float(np.mean(vals))

    out = {"src": src_name, "budgets": {}}
    sub_dir = work / "subsets_x"
    rng = np.random.default_rng(0)
    for b, m, lam, pref in ((0.1, 0.5, 0.02, "easy"), (0.3, 0.75, 0.01, "hard")):
        tag = f"__{src_name}-forg__{src_name}-l4"
        files = {"FL": f"b{b:g}_fl__none__{src_name}-l4",
                 "FL+mid": f"b{b:g}_combined_mid{m:g}_lam{lam:g}{tag}",
                 "Top-k mid": f"b{b:g}_topk_mid{m:g}__{src_name}-forg__none",
                 "Pre-filter": f"b{b:g}_prefilter_{pref}{tag}",
                 "Top-k easy": f"b{b:g}_topk_easy__{src_name}-forg__none",
                 "Top-k hard": f"b{b:g}_topk_hard__{src_name}-forg__none"}
        subs = {"Random": select_subset(Method("random"), b, labels, rank, None, device, seed=0)}
        for name, f in files.items():
            p = sub_dir / f"{f}.npz"
            if p.exists():
                subs[name] = np.load(p)["pos"]
        res = {"k": int(len(subs["Random"])), "methods": {}}
        for name, pos in subs.items():
            res["methods"][name] = {
                "rank_hist": np.histogram(rank[pos], bins=20, range=(0, 1))[0].tolist(),
                "rank_mean": float(rank[pos].mean()),
                "fl_value": coverage_stats(pos, labels, feats, device)[0],
                "nn_sim": nn_sim(pos), "typicality": float(typ[pos].mean()),
            }
        names = list(subs)
        res["names"] = names
        res["overlap"] = [[round(len(np.intersect1d(subs[a], subs[c])) / len(subs[a]), 4) for c in names] for a in names]
        if "FL" in subs and "FL+mid" in subs:
            dropped = np.setdiff1d(subs["FL"], subs["FL+mid"])
            added = np.setdiff1d(subs["FL+mid"], subs["FL"])
            kept = np.intersect1d(subs["FL"], subs["FL+mid"])
            diff = {}
            for name, pos in (("dropped", dropped), ("added", added), ("kept", kept)):
                pick = rng.choice(pos, size=min(40, len(pos)), replace=False)
                diff[name] = {"n": int(len(pos)), "rank_hist": np.histogram(rank[pos], bins=20, range=(0, 1))[0].tolist(),
                              "rank_mean": float(rank[pos].mean()), "typicality": float(typ[pos].mean()),
                              "examples": [{"train_idx": int(pool_idx[j]), "label": int(labels[j]),
                                            "rank": round(float(rank[j]), 3), "typ": round(float(typ[j]), 3)}
                                           for j in pick]}
            res["fl_vs_flmid"] = diff
        res["pool_typicality"] = float(typ.mean())
        out["budgets"][f"{b:g}"] = res
    emit(work, f"subsets_{src_name}", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["scores", "subsets"])
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--src", default="p2", choices=["p1", "p2"])
    args = ap.parse_args()
    work = Path(args.work_dir)
    if args.part == "scores":
        part_scores(work)
    else:
        part_subsets(work, args.data_dir, args.src)


if __name__ == "__main__":
    main()
