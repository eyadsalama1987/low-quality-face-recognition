"""Self-calibration: learn the projections from the system's own confident
matches, without any labelled surveillance image.

Unlabelled pool = surveillance images of the TRAINING subjects (their labels
are never read). Each pool image is matched against ALL 130 gallery
photographs (so wrong pseudo-labels, including test-subject identities, can
occur as in deployment). The pool images are ranked by the margin between the
best and the second-best cosine score and the most confident fraction p is
kept (p = 0.5 fixed in advance; 0.3 and 0.7 reported as sensitivity), with
the best match as pseudo-identity. m_L = mean of the whole unlabelled pool.
W is fitted on (gallery photo, pseudo-labelled probe) pairs; optionally a
second round re-labels the pool with the projected features.
alpha: 0.7 fixed (median of the values selected on labelled data would be
circular, so the middle of the grid is used).
Same 5 splits as run_scface.py.  Results -> results/scface_selfcal.md
"""
import argparse
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv, l2n
from run_scface import ALPHAS, DIST_NAME

ALPHA = 0.7


def pseudo_label(Gp, gid, Pp, frac):
    S = Pp @ Gp.T
    o = np.argsort(-S, axis=1)
    top, second = S[np.arange(len(S)), o[:, 0]], S[np.arange(len(S)), o[:, 1]]
    margin = top - second
    keep = margin >= np.quantile(margin, 1 - frac)
    return keep, gid[o[:, 0]]


def fit_pseudo(Xg, gid, Xpool, keep, lab, alpha, ml):
    used = np.isin(gid, lab[keep])
    m = CoupledDiscriminant(alpha=alpha).fit(Xg[used], gid[used], Xpool[keep], lab[keep])
    # m_L from the whole unlabelled pool, then refit W with that centring
    Xg_, Xp_ = l2n(Xg[used]), l2n(Xpool[keep])
    m.ml = ml
    Zh, Zl = Xg_ - m.mh, Xp_ - m.ml
    cs = np.unique(gid[used])
    M = np.stack([Zh[gid[used] == c].mean(0) for c in cs])
    D = Zl - M[np.searchsorted(cs, lab[keep])]
    Sw = D.T @ D / len(D)
    d = Sw.shape[0]
    S = (1 - alpha) * d * Sw / np.trace(Sw) + alpha * np.eye(d)
    w, V = np.linalg.eigh(S)
    m.W = V @ np.diag(w ** -0.5) @ V.T
    return m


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
    subjects = np.unique(subj)
    Xg, gid = X[H], subj[H]                      # all 130 gallery photographs

    table, prec = {}, {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        pool, pool_true = X[tr & L], subj[tr & L]   # pool_true only for reporting precision
        ml = l2n(pool).mean(0)

        real, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                         X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        centring = CoupledDiscriminant(alpha=1.0).fit(X[tr & H], subj[tr & H], pool, pool_true)
        variants = [("InsightFace only", Raw()), ("Domain centring only (unlabelled)", centring),
                    ("Proposed, real labelled pairs", real)]
        for frac in (0.3, 0.5, 0.7):
            keep, lab = pseudo_label(l2n(Xg), gid, l2n(pool), frac)
            prec.setdefault((frac, 1), []).append(((lab == pool_true)[keep].mean(), keep.sum()))
            m1 = fit_pseudo(Xg, gid, pool, keep, lab, ALPHA, ml)
            variants.append((f"Self-calibration, p = {frac:g}", m1))
            # round 2: re-label with the projected features
            keep2, lab2 = pseudo_label(m1.transform_h(Xg), gid, m1.transform_l(pool), frac)
            prec.setdefault((frac, 2), []).append(((lab2 == pool_true)[keep2].mean(), keep2.sum()))
            m2 = fit_pseudo(Xg, gid, pool, keep2, lab2, ALPHA, ml)
            variants.append((f"Self-calibration, p = {frac:g}, 2 rounds", m2))
        for name, m in variants:
            G = m.transform_h(X[~tr & H])
            for dd in (1, 2, 3, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                r = evaluate(G, subj[~tr & H], m.transform_l(X[sel]), subj[sel])
                r.pop("_roc")
                table.setdefault((dd, name), []).append(r)
        print("split", seed, "done", flush=True)

    for (frac, rnd), v in sorted(prec.items()):
        print(f"pseudo-label precision p={frac:g} round {rnd}: {np.mean([x[0] for x in v]):.3f} "
              f"({np.mean([x[1] for x in v]):.0f} images kept)")
    from src.raw import dump_raw
    dump_raw("scface_selfcal", table)
    keys = ["rank1", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    order = [v[0] for v in variants]
    lines = ["| Distance | Method | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for (dd, name), runs in sorted(table.items(), key=lambda kv: (kv[0][0] == 0, kv[0][0], order.index(kv[0][1]))):
        cells = [f"{np.mean([r[x] for r in runs]):.3f} ± {np.std([r[x] for r in runs]):.3f}" for x in keys]
        lines.append(f"| {DIST_NAME[dd]} | {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/scface_selfcal.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
