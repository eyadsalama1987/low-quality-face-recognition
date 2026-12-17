"""Quality-adaptive coupled discriminant projections on SCface.

Quality q of a surveillance probe = inter-ocular distance in pixels (from the
eye landmarks; at deployment the InsightFace detector gives the same points).
Training probes are divided into quality bins (quantiles of q on TRAINING
subjects); each bin gets its own probe mean m_L(b), so the correction of a
probe depends on how degraded it is. W and m_H stay shared, so the gallery is
projected once, exactly as in the non-adaptive method.

Variants (same 5 splits as run_scface.py, alpha chosen by inner CV):
  Proposed                       one m_L for all probes
  Proposed, adaptive (B bins)    m_L per quality bin, W from bin-centred scatter
Results -> results/scface_adaptive.md
"""
import argparse
import os

import numpy as np

from src import datasets
from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import CoupledDiscriminant, fit_cv, l2n
from run_scface import ALPHAS, DIST_NAME


class AdaptiveCoupled:
    """Probe features carry their quality q as an extra last column."""

    def __init__(self, alpha=0.8, bins=3):
        self.alpha, self.bins = alpha, bins

    def _bin(self, q):
        return np.searchsorted(self.edges, q, side="right")

    def fit(self, Xh, yh, XLq, yl):
        Xl, q = l2n(XLq[:, :-1]), XLq[:, -1]
        Xh = l2n(Xh)
        d = Xh.shape[1]
        self.edges = np.quantile(q, np.linspace(0, 1, self.bins + 1)[1:-1])
        b = self._bin(q)
        self.mh = Xh.mean(0)
        self.ml = np.stack([Xl[b == k].mean(0) if (b == k).any() else Xl.mean(0) for k in range(self.bins)])
        Zh, Zl = Xh - self.mh, Xl - self.ml[b]
        cs = np.unique(yh)
        M = np.stack([Zh[yh == c].mean(0) for c in cs])
        D = Zl - M[np.searchsorted(cs, yl)]
        Sw = D.T @ D / len(D)
        S = (1 - self.alpha) * d * Sw / np.trace(Sw) + self.alpha * np.eye(d)
        w, V = np.linalg.eigh(S)
        self.W = V @ np.diag(w ** -0.5) @ V.T
        return self

    def transform_h(self, X):
        return l2n((l2n(X) - self.mh) @ self.W)

    def transform_l(self, XLq):
        X, q = l2n(XLq[:, :-1]), XLq[:, -1]
        return l2n((X - self.ml[self._bin(q)]) @ self.W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"

    samples = datasets.scface(cfg["scface_root"])
    assert len(samples) == len(X)
    assert all(s["subject"] == subj[i] and s["domain"] == dom[i] for i, s in enumerate(samples))
    iod = np.array([np.linalg.norm(s["lmk"][0] - s["lmk"][1]) if s["lmk"] is not None else np.nan
                    for s in samples])
    assert not np.isnan(iod[L]).any()
    for dd in (1, 2, 3):
        v = iod[L & (dist == dd)]
        print(f"inter-ocular distance, {DIST_NAME[dd]}: median {np.median(v):.1f} px "
              f"(5-95%: {np.percentile(v, 5):.1f}-{np.percentile(v, 95):.1f})")
    XLq = np.hstack([X, iod[:, None]])
    subjects = np.unique(subj)

    table = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        models = []
        m, al = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                       X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        models.append(("Proposed", m, False))
        for B in (2, 3, 4, 6):
            m, ab = fit_cv(lambda g: AdaptiveCoupled(alpha=g, bins=B), ALPHAS,
                           X[tr & H], subj[tr & H], XLq[tr & L], subj[tr & L], seed=seed)
            models.append((f"Proposed, quality-adaptive ({B} bins)", m, True))
        for name, m, needs_q in models:
            G = m.transform_h(X[~tr & H])
            for dd in (1, 2, 3, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                P = m.transform_l(XLq[sel] if needs_q else X[sel])
                r = evaluate(G, subj[~tr & H], P, subj[sel])
                r.pop("_roc")
                table.setdefault((dd, name), []).append(r)
        print("split", seed, "done", flush=True)

    from src.raw import dump_raw
    dump_raw("scface_adaptive", table)
    keys = ["rank1", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    lines = ["| Distance | Method | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for (dd, name), runs in sorted(table.items(), key=lambda kv: (kv[0][0] == 0, kv[0][0])):
        cells = [f"{np.mean([r[x] for r in runs]):.3f} ± {np.std([r[x] for r in runs]):.3f}" for x in keys]
        lines.append(f"| {DIST_NAME[dd]} | {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/scface_adaptive.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
