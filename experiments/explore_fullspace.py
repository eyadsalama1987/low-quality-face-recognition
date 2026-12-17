"""Exploration: full-space coupled corrections vs raw features on SCface.

Hyper-parameters are chosen by inner cross-validation over the TRAINING
subjects only (5 folds of the 50), never on test subjects.

    python experiments/explore_fullspace.py --config configs/paths_pod_fast.yaml
"""
import argparse
import itertools
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import evaluate  # noqa: E402
from src.methods import l2n  # noqa: E402


def class_means(X, y):
    cs = np.unique(y)
    return cs, np.stack([X[y == c].mean(0) for c in cs])


def fit(Xh, yh, Xl, yl, center=True, alpha=None, lam=None):
    """Return (th, tl) transforms.
    center : subtract a domain-specific mean (m_H for gallery, m_L for probes)
    alpha  : shrinkage of the cross-domain within-class covariance (WCCN);
             None = no whitening, 1.0 = identity
    lam    : ridge mapping of probes towards their class gallery mean,
             regularised towards the identity; None = no mapping
    """
    Xh, Xl = l2n(Xh), l2n(Xl)
    mh = Xh.mean(0) if center else 0
    ml = Xl.mean(0) if center else 0
    Zh, Zl = Xh - mh, Xl - ml
    d = Xh.shape[1]
    A = np.eye(d)
    if lam is not None:
        cs, M = class_means(Zh, yh)
        T = M[np.searchsorted(cs, yl)]
        A = np.linalg.solve(Zl.T @ Zl + lam * np.eye(d), Zl.T @ T + lam * np.eye(d))
    W = np.eye(d)
    if alpha is not None:
        cs, M = class_means(Zh, yh)
        D = Zl @ A - M[np.searchsorted(cs, yl)]
        S = D.T @ D / len(D)
        S = (1 - alpha) * S / np.trace(S) * d + alpha * np.eye(d)
        w, V = np.linalg.eigh(S)
        W = V @ np.diag(w ** -0.5) @ V.T
    th = lambda X: l2n((l2n(X) - mh) @ W)
    tl = lambda X: l2n(((l2n(X) - ml) @ A) @ W)
    return th, tl


def score(th, tl, X, subj, dom, dist, sel_subj):
    m = np.isin(subj, sel_subj)
    H, L = m & (dom == "H"), m & (dom == "L")
    r = evaluate(th(X[H]), subj[H], tl(X[L]), subj[L])
    return r["rank1"] - r["eer"]


def inner_cv(X, subj, dom, dist, train_subj, grid, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_subj)
    parts = np.array_split(perm, folds)
    best, best_s = None, -9
    for params in grid:
        s = 0
        for k in range(folds):
            va = parts[k]
            tr = np.setdiff1d(train_subj, va)
            mt = np.isin(subj, tr)
            th, tl = fit(X[mt & (dom == "H")], subj[mt & (dom == "H")],
                         X[mt & (dom == "L")], subj[mt & (dom == "L")], **params)
            s += score(th, tl, X, subj, dom, dist, va)
        if s > best_s:
            best, best_s = params, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths_pod_fast.yaml")
    ap.add_argument("--feats", default="feats")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d[a.feats], d["subject"], d["domain"], d["dist"]
    subjects = np.unique(subj)

    alphas = [None, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
    lams = [None, 1, 3, 10, 30, 100]
    variants = {
        "raw": [dict(center=False)],
        "domain centering": [dict(center=True)],
        "centering + WCCN": [dict(center=True, alpha=x) for x in alphas[1:]],
        "WCCN (no centering)": [dict(center=False, alpha=x) for x in alphas[1:]],
    }
    rows = {}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = rng.choice(subjects, 50, replace=False)
        test = np.setdiff1d(subjects, train)
        mt = np.isin(subj, train)
        for name, grid in variants.items():
            p = grid[0] if len(grid) == 1 else inner_cv(X, subj, dom, dist, train, grid, seed=seed)
            th, tl = fit(X[mt & (dom == "H")], subj[mt & (dom == "H")], X[mt & (dom == "L")], subj[mt & (dom == "L")], **p)
            te = np.isin(subj, test)
            G = th(X[te & (dom == "H")])
            for dd in (1, 2, 3, 0):
                sel = te & (dom == "L") & ((dist == dd) if dd else True)
                r = evaluate(G, subj[te & (dom == "H")], tl(X[sel]), subj[sel])
                rows.setdefault((name, dd), []).append((r["rank1"], r["eer"], r["confident_false_match@far=0.01"], str(p)))
    names = {1: "far", 2: "middle", 3: "close", 0: "all"}
    print(f"{'method':28s} {'dist':6s} rank1           eer             conf-false-match")
    for (name, dd), v in rows.items():
        v = np.array([x[:3] for x in v], dtype=float)
        m, s = v.mean(0), v.std(0)
        print(f"{name:28s} {names[dd]:6s} {m[0]:.3f}±{s[0]:.3f}  {m[1]:.3f}±{s[1]:.3f}  {m[2]:.3f}±{s[2]:.3f}")
    print("\nchosen params per split:")
    for name in variants:
        print(name, [x[3] for x in rows[(name, 0)]])


if __name__ == "__main__":
    main()
