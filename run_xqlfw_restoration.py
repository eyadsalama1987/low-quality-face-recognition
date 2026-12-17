"""XQLFW verification with restored images (official 10-fold protocol, same
threshold rule as run_xqlfw.py). For each restorer two settings:
  * restore the low-quality image of each pair only (lower official score)
  * restore both images
plus the same-pipeline control (--method none) and the original features.
Results -> results/xqlfw_restoration.md
"""
import argparse
import glob
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src import datasets
from src.extract import load_cfg
from run_xqlfw import read_scores, fold_accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    base = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    row = {os.path.basename(str(p)): i for i, p in enumerate(base["paths"])}
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    lo, hi, y = [], [], []
    for pa, pb, same in pairs:
        na, nb = os.path.basename(pa), os.path.basename(pb)
        l, h = (na, nb) if q[na] <= q[nb] else (nb, na)
        lo.append(row[l]); hi.append(row[h]); y.append(same)
    lo, hi, y = map(np.array, (lo, hi, y))

    def score(Fl, Fh):
        Fl = Fl / np.linalg.norm(Fl, axis=1, keepdims=True)
        Fh = Fh / np.linalg.norm(Fh, axis=1, keepdims=True)
        return np.sum(Fl[lo] * Fh[hi], axis=1)

    rows = [("Original images", score(base["feats"], base["feats"]))]
    for p in sorted(glob.glob(os.path.join(cfg["work_dir"], "xqlfw_restored_*.npz"))):
        tag = os.path.basename(p)[len("xqlfw_restored_"):-4]
        r = np.load(p)
        assert (r["paths"] == base["paths"]).all()
        if tag == "none":
            rows.append(("No restoration (same-pipeline control), both images", score(r["feats"], r["feats"])))
            continue
        rows.append((f"{tag}, low-quality image restored", score(r["feats"], base["feats"])))
        rows.append((f"{tag}, both images restored", score(r["feats"], r["feats"])))

    lines = ["| Setting | Accuracy (10 folds) | AUC | TAR@FAR=1% |", "|---|---|---|---|"]
    folds = {}
    for name, s in rows:
        acc = fold_accuracy(s, y)
        folds[name] = acc.tolist()
        fpr, tpr, _ = roc_curve(y, s)
        tar = tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]
        lines.append(f"| {name} | {acc.mean():.4f} ± {acc.std():.4f} | {roc_auc_score(y, s):.4f} | {tar:.4f} |")
        print(lines[-1], flush=True)
    from src.raw import dump_raw
    dump_raw("xqlfw_restoration", folds)
    os.makedirs("results", exist_ok=True)
    with open("results/xqlfw_restoration.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
