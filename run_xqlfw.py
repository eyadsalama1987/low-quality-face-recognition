"""Cross-dataset test: projections learned on SCface, tested on XQLFW.

Every method is fitted on ALL 130 SCface subjects (mugshots = H, surveillance
frames = L); nothing is learned from XQLFW. For each XQLFW pair, the image with
the lower official quality score (xqlfw_scores.txt) is treated as the
low-quality probe (transform_l) and the other as the gallery image (transform_h).

Protocol: the official 10 folds of 600 pairs. In each fold the verification
threshold is chosen on the other 9 folds (best accuracy) and applied to the
held-out fold; mean +- std of the 10 accuracies is reported, plus AUC and
TAR at FAR = 1% over all 6,000 pairs.
Results -> results/xqlfw_results.md
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src import datasets
from src.extract import load_cfg
from src.methods import Raw, PCAWhiten, JointLDA, CoupledLDA, CoupledDiscriminant, fit_cv
from run_scface import ALPHAS


def read_scores(path):
    q = {}
    with open(path) as f:
        next(f)
        for line in f:
            t = line.split()
            if len(t) == 3:
                q[f"{t[0]}_{int(t[1]):04d}.jpg"] = float(t[2])
    return q


def fold_accuracy(s, y, folds=10):
    idx = np.array_split(np.arange(len(s)), folds)
    accs = []
    for k in range(folds):
        te = idx[k]
        tr = np.concatenate([idx[j] for j in range(folds) if j != k])
        cand = np.unique(s[tr])
        acc_tr = [((s[tr] >= t) == y[tr]).mean() for t in cand]
        thr = cand[int(np.argmax(acc_tr))]
        accs.append(((s[te] >= thr) == y[te]).mean())
    return np.array(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)

    sc = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom = sc["feats"], sc["subject"], sc["domain"]
    H, L = dom == "H", dom == "L"

    xq = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    row = {os.path.basename(p): i for i, p in enumerate(xq["paths"])}
    F = xq["feats"]
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    assert len(pairs) == 6000, len(pairs)
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    ia, ib, y, qa, qb = [], [], [], [], []
    for pa, pb, same in pairs:
        na, nb = os.path.basename(pa), os.path.basename(pb)
        ia.append(row[na]); ib.append(row[nb]); y.append(same)
        qa.append(q[na]); qb.append(q[nb])
    ia, ib, y, qa, qb = map(np.array, (ia, ib, y, qa, qb))
    a_is_low = qa <= qb
    low = np.where(a_is_low, ia, ib)
    high = np.where(a_is_low, ib, ia)
    print(f"{len(y)} pairs, {y.sum()} genuine; median quality gap {np.median(np.abs(qa - qb)):.3f}")

    models = [("Raw features", Raw()), ("PCA-whitening", PCAWhiten()), ("Joint LDA", JointLDA()),
              ("Coupled LDA, reduced dimensions (first version)", CoupledLDA(coupling=1.0)),
              ("Domain centring only", CoupledDiscriminant(alpha=1.0))]
    for _, m in models:
        m.fit(X[H], subj[H], X[L], subj[L])
    ours, alpha = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                         X[H], subj[H], X[L], subj[L], seed=0)
    models.append((f"Coupled discriminant projections (proposed, a = {alpha:g})", ours))

    lines = ["| Method | Accuracy (10 folds) | AUC | TAR@FAR=1% |", "|---|---|---|---|"]
    folds = {}
    for name, m in models:
        s = np.sum(m.transform_h(F[high]) * m.transform_l(F[low]), axis=1)
        acc = fold_accuracy(s, y)
        folds[name] = acc.tolist()
        fpr, tpr, _ = roc_curve(y, s)
        tar = tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]
        lines.append(f"| {name} | {acc.mean():.4f} ± {acc.std():.4f} | {roc_auc_score(y, s):.4f} | {tar:.4f} |")
        print(lines[-1], flush=True)
    from src.raw import dump_raw
    dump_raw("xqlfw_results", folds)
    md ="\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/xqlfw_results.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
