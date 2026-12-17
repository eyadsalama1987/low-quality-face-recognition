"""Compare generative restoration (GFPGAN / CodeFormer) with the proposed
coupled discriminant projection on exactly the same SCface splits as
run_scface.py (same seeds -> same 50 train / 80 test subjects).

For every work/restored_<tag>.npz (from src.restore) the surveillance probes
are replaced by their restored embeddings; the mugshot gallery is unchanged.
Two rows per restoration:
  * "<tag>"          -- restoration alone (raw cosine, InsightFace only)
  * "<tag> + ours"   -- ours trained and applied on the restored probes
and two reference rows on the original (unrestored) probes:
  * "InsightFace only" and "Coupled Discriminant (ours)".
Results -> results/scface_restoration.md
"""
import argparse
import glob
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv
from run_scface import ALPHAS, DIST_NAME


def run(X, subj, dom, dist, tr, seed, use_ours):
    H, L = dom == "H", dom == "L"
    if use_ours:
        m, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                      X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
    else:
        m = Raw()
    G = m.transform_h(X[~tr & H])
    out = {}
    for dd in (1, 2, 3, 0):
        sel = ~tr & L & ((dist == dd) if dd else True)
        r = evaluate(G, subj[~tr & H], m.transform_l(X[sel]), subj[sel])
        r.pop("_roc")
        out[dd] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X0, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    L = dom == "L"
    subjects = np.unique(subj)

    variants = {"original probes": X0}
    for p in sorted(glob.glob(os.path.join(cfg["work_dir"], "restored_*.npz"))):
        tag = os.path.basename(p)[len("restored_"):-4]
        r = np.load(p)
        # restored probes must be in the same order as the L rows of scface_feats
        assert len(r["feats"]) == L.sum(), (tag, len(r["feats"]), L.sum())
        assert (r["subject"] == subj[L]).all() and (r["dist"] == dist[L]).all(), tag
        X = X0.copy()
        X[L] = r["feats"]
        variants[tag] = X

    table = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        for tag, X in variants.items():
            for use_ours in (False, True):
                if tag == "original probes":
                    label = "Coupled Discriminant (ours)" if use_ours else "InsightFace only"
                else:
                    label = f"{tag} + ours" if use_ours else tag
                for dd, r in run(X, subj, dom, dist, tr, seed, use_ours).items():
                    table.setdefault((label, dd), []).append(r)
        print("split", seed, "done", flush=True)

    from src.raw import dump_raw
    dump_raw("scface_restoration", table)
    keys = ["rank1", "rank5", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    lines = ["| Method | Distance | " + " | ".join(keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for (label, dd), runs in sorted(table.items(), key=lambda kv: (kv[0][1] == 0, kv[0][1], kv[0][0])):
        cells = [f"{np.mean([r[k] for r in runs]):.3f} ± {np.std([r[k] for r in runs]):.3f}" for k in keys]
        lines.append(f"| {label} | {DIST_NAME[dd]} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/scface_restoration.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
