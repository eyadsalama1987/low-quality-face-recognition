"""Direct WCCN baseline on SCface (same five subject splits, extractor, alignment
and evaluation as run_scface.py): WCCN with the shrinkage chosen by the same
inner cross-validation as the proposed method, and WCCN with almost no shrinkage.

    python run_wccn.py
Output: results/raw/scface_wccn.json (same layout as scface_results.json)
"""
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import WCCN, fit_cv
from run_scface import ALPHAS


def main():
    cfg = load_cfg("configs/paths.yaml")
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)
    table = {}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        cv, a = fit_cv(lambda g: WCCN(alpha=g), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        low = WCCN(alpha=0.01).fit(X[tr & H], subj[tr & H], X[tr & L], subj[tr & L])
        for label, m in (("WCCN, shrinkage by cross-validation", cv), ("WCCN, shrinkage 0.01", low)):
            G = m.transform_h(X[~tr & H])
            for dd in (1, 2, 3, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                r = evaluate(G, subj[~tr & H], m.transform_l(X[sel]), subj[sel]); r.pop("_roc")
                table.setdefault((label, dd), []).append(r)
        print("split", seed, "alpha", a, "rank-1 4.20 m", round(100 * table[("WCCN, shrinkage by cross-validation", 1)][-1]["rank1"], 1), flush=True)
    from src.raw import dump_raw
    dump_raw("scface_wccn", table)
    for k in ("WCCN, shrinkage by cross-validation", "WCCN, shrinkage 0.01"):
        r = table[(k, 1)]
        print(k, "rank-1 4.20 m", round(100 * np.mean([x["rank1"] for x in r]), 1), "CFM", round(100 * np.mean([x["confident_false_match@far=0.01"] for x in r]), 1))


if __name__ == "__main__":
    main()
