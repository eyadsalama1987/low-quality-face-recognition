"""XQLFW with calibration on the same kind of degradation.

For each of the 10 official folds, the projections are fitted on the genuine
pairs of the OTHER nine folds (higher-quality image -> H, lower -> L, label =
identity), after removing every identity that appears in the test fold, and
are applied to the test fold. The threshold is chosen on the nine calibration
folds, as in run_xqlfw.py. Variants:
  * SCface only            (= run_xqlfw.py, for reference)
  * XQLFW calibration      (fitted on XQLFW calibration pairs only)
  * SCface + XQLFW         (both training sets pooled)
Results -> results/xqlfw_calibration.md
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src import datasets
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv
from run_scface import ALPHAS
from run_xqlfw import read_scores


def best_threshold(s, y):
    cand = np.unique(s)
    acc = [((s >= t) == y).mean() for t in cand]
    return cand[int(np.argmax(acc))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)

    sc = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    SX, Ssubj, Sdom = sc["feats"], sc["subject"].astype(str), sc["domain"]
    SH, SL = Sdom == "H", Sdom == "L"
    Ssubj = np.array(["scface_" + s for s in Ssubj])

    xq = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    row = {os.path.basename(p): i for i, p in enumerate(xq["paths"])}
    F = xq["feats"]
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    name = lambda p: os.path.basename(p).rsplit("_", 1)[0]
    P = []
    for pa, pb, same in pairs:
        na, nb = os.path.basename(pa), os.path.basename(pb)
        lo, hi = (na, nb) if q[na] <= q[nb] else (nb, na)
        P.append((row[hi], row[lo], same, name(pa), name(pb)))
    hi_i = np.array([p[0] for p in P]); lo_i = np.array([p[1] for p in P])
    y = np.array([p[2] for p in P]); fold = np.repeat(np.arange(10), 600)
    ids_a = np.array([p[3] for p in P]); ids_b = np.array([p[4] for p in P])

    # integer subject labels, exactly as in run_xqlfw.py (same CV folds -> same alpha)
    Sint = sc["subject"]
    scface_ours, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                            SX[SH], Sint[SH], SX[SL], Sint[SL], seed=0)

    res = {}
    for k in range(10):
        te = fold == k
        test_ids = set(ids_a[te]) | set(ids_b[te])
        cal = (~te) & y & ~np.isin(ids_a, list(test_ids))
        # unique (image, role) samples from the calibration genuine pairs
        hs = sorted(set(hi_i[cal].tolist())); ls = sorted(set(lo_i[cal].tolist()) - set(hs))
        lab = {}
        for h, l, nm in zip(hi_i[cal], lo_i[cal], ids_a[cal]):
            lab[h] = nm; lab[l] = nm
        Xh, yh = F[hs], np.array([lab[i] for i in hs])
        Xl, yl = F[ls], np.array([lab[i] for i in ls])
        keep = np.isin(yl, yh)
        Xl, yl = Xl[keep], yl[keep]

        xq_ours, ax = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, Xh, yh, Xl, yl, seed=k)
        both_ours, ab = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                               np.vstack([SX[SH], Xh]), np.concatenate([Ssubj[SH], yh]),
                               np.vstack([SX[SL], Xl]), np.concatenate([Ssubj[SL], yl]), seed=k)
        print(f"fold {k}: {len(hs)} H / {len(Xl)} L calibration images, "
              f"{len(np.unique(yh))} identities; alpha xqlfw={ax:g} both={ab:g}", flush=True)
        for nm, m in (("InsightFace only", Raw()), ("Proposed, SCface only", scface_ours),
                      ("Proposed, XQLFW calibration", xq_ours),
                      ("Proposed, SCface + XQLFW calibration", both_ours)):
            s = np.sum(m.transform_h(F[hi_i]) * m.transform_l(F[lo_i]), axis=1)
            thr = best_threshold(s[~te], y[~te])
            r = res.setdefault(nm, {"acc": [], "s": np.zeros(len(y))})
            r["acc"].append(((s[te] >= thr) == y[te]).mean())
            r["s"][te] = s[te]

    from src.raw import dump_raw
    dump_raw("xqlfw_calibration", {nm: r["acc"] for nm, r in res.items()})
    lines = ["| Method | Accuracy (10 folds) | AUC | TAR@FAR=1% |", "|---|---|---|---|"]
    for nm, r in res.items():
        acc = np.array(r["acc"])
        fpr, tpr, _ = roc_curve(y, r["s"])
        tar = tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]
        lines.append(f"| {nm} | {acc.mean():.4f} ± {acc.std():.4f} | {roc_auc_score(y, r['s']):.4f} | {tar:.4f} |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/xqlfw_calibration.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
