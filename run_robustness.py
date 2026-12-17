"""Robustness checks on SCface (landmark alignment, 4.20 m and all distances).

(a) 20 random 50/80 subject splits (seeds 0-19) for raw features, the proposed
    projections (alpha by inner CV) and self-calibration (p = 0.5): mean and
    95% CI of rank-1 and confident false matches.
(b) alpha sensitivity: the proposed projections with a FIXED alpha from
    0.1 to 1.0 on the main five splits (no inner CV).
Output: results/robustness.md, results/raw/robustness.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import t as tdist

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv, l2n
from run_scface import ALPHAS
from run_selfcal import pseudo_label, fit_pseudo, ALPHA

C = "confident_false_match@far=0.01"


def ci(v):
    v = np.asarray(v, float)
    return 100 * v.mean(), 100 * tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)

    def split(seed):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        return np.array([s in train for s in subj])

    def ev(m, tr):
        out = {}
        for dd in (1, 0):
            sel = ~tr & L & ((dist == dd) if dd else True)
            r = evaluate(m.transform_h(X[~tr & H]), subj[~tr & H], m.transform_l(X[sel]), subj[sel])
            out[dd] = {"rank1": r["rank1"], "cfm": r[C]}
        return out

    raw20 = {}
    for seed in range(20):
        tr = split(seed)
        ours, al = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        pool = X[tr & L]
        keep, lab = pseudo_label(l2n(X[H]), subj[H], l2n(pool), 0.5)
        sc = fit_pseudo(X[H], subj[H], pool, keep, lab, ALPHA, l2n(pool).mean(0))
        for name, m in (("Raw features", Raw()), ("Proposed, labelled pairs", ours), ("Self-calibration, p = 0.5", sc)):
            raw20.setdefault(name, []).append(ev(m, tr))
        print("split", seed, "alpha", al, flush=True)

    alphas = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    sens = {}
    for alpha in alphas:
        for seed in range(5):
            tr = split(seed)
            m = CoupledDiscriminant(alpha=alpha).fit(X[tr & H], subj[tr & H], X[tr & L], subj[tr & L])
            sens.setdefault(alpha, []).append(ev(m, tr))

    os.makedirs("results/raw", exist_ok=True)
    json.dump({"splits20": raw20, "alpha": {str(k): v for k, v in sens.items()}},
              open("results/raw/robustness.json", "w"), indent=1)
    L1 = ["(a) 20 random subject splits", "", "| Method | Rank-1, 4.20 m | CFM, 4.20 m | Rank-1, all | CFM, all |", "|---|---|---|---|---|"]
    for name, runs in raw20.items():
        cells = []
        for dd, k in ((1, "rank1"), (1, "cfm"), (0, "rank1"), (0, "cfm")):
            m, h = ci([r[dd][k] for r in runs]); cells.append(f"{m:.1f} ± {h:.1f}")
        L1.append(f"| {name} | " + " | ".join(cells) + " |")
    L1 += ["", "(b) fixed alpha, five main splits", "", "| alpha | Rank-1, 4.20 m | CFM, 4.20 m | Rank-1, all |", "|---|---|---|---|"]
    for alpha in alphas:
        runs = sens[alpha]
        c1, c2, c3 = ci([r[1]["rank1"] for r in runs]), ci([r[1]["cfm"] for r in runs]), ci([r[0]["rank1"] for r in runs])
        L1.append(f"| {alpha:g} | {c1[0]:.1f} ± {c1[1]:.1f} | {c2[0]:.1f} ± {c2[1]:.1f} | {c3[0]:.1f} ± {c3[1]:.1f} |")
    md = "\n".join(L1)
    open("results/robustness.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
