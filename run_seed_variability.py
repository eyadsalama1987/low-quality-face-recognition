"""Same probe, different person? Run-to-run variability of the diffusion restorers.

DiffBIR and DifFace sample from a diffusion model, so the restored face depends
on the random seed. Every SCface probe at 4.20 m was restored three times per
restorer (the authors' default seed and two others); this script embeds the
restored faces and, on the five usual splits (raw buffalo_l features, gallery
of the 80 test mugshots), reports rank-1 accuracy per seed, the share of probes
whose top-1 identity differs between seeds, and the share that is correct with
one seed and wrong with another.

    python run_seed_variability.py --runs diffbir=/root/rout/diffbir_scface,/root/rout/diffbir_s1,/root/rout/diffbir_s2 ...
Output: results/seed_variability.md, results/raw/seed_variability.json
"""
import argparse
import json
import os

import cv2
import numpy as np

from src import datasets
from src.extract import load_cfg, build_app, embed_aligned
from src.restore import to112


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--runs", nargs="+", required=True, help="tag=dir1,dir2,dir3 (restored faces named <index>.png)")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    app = build_app(cfg["insightface_root"])
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    lidx = np.where(L)[0]                         # row of every probe (loop index i -> X row lidx[i])
    far = np.where(dist[L] == 1)[0]               # loop indices of the 4.20 m probes
    subjects = np.unique(subj)
    out, raw = [], {}
    for spec in a.runs:
        tag, dirs = spec.split("=")
        E = []
        for dr in dirs.split(","):
            F = []
            for i in far:
                im = cv2.imread(os.path.join(dr, f"{i:05d}.png"))
                if im.shape[:2] != (512, 512):
                    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
                f = embed_aligned(app, to112(im)); F.append(f / np.linalg.norm(f))
            E.append(np.stack(F))
        acc, differ, flip, ndist = [], [], [], []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            train = set(rng.choice(subjects, 50, replace=False).tolist())
            te = np.array([subj[lidx[i]] not in train for i in far])
            g = H & np.array([s not in train for s in subj])
            G = X[g] / np.linalg.norm(X[g], axis=1, keepdims=True)
            gid, truth = subj[g], subj[lidx[far]][te]
            top = np.stack([gid[np.argmax(e[te] @ G.T, axis=1)] for e in E])      # seeds x probes
            ok = top == truth[None]
            acc.append(ok.mean(1).tolist())
            differ.append(float((top != top[0]).any(0).mean()))
            flip.append(float((ok.any(0) & ~ok.all(0)).mean()))
            ndist.append(float(np.mean([len(set(top[:, j])) for j in range(top.shape[1])])))
        raw[tag] = {"acc": acc, "differ": differ, "flip": flip, "ndistinct": ndist}
        A = np.array(acc)
        out.append(f"| {tag} | " + " / ".join(f"{100 * A[:, k].mean():.1f}" for k in range(A.shape[1]))
                   + f" | {100 * np.mean(differ):.1f} | {100 * np.mean(flip):.1f} | {np.mean(ndist):.2f} |")
        print(out[-1], flush=True)
    md = "\n".join(["| Restorer | Rank-1 per seed (%) | Top-1 identity differs between seeds (%) | "
                    "Correct with one seed, wrong with another (%) | Distinct top-1 identities per probe (of 3) |",
                    "|---|---|---|---|---|"] + out)
    os.makedirs("results/raw", exist_ok=True)
    json.dump(raw, open("results/raw/seed_variability.json", "w"), indent=1)
    open("results/seed_variability.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
