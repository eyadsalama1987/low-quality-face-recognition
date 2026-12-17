"""Confident false matches with a threshold fixed WITHOUT the test subjects.

The CFM column of the main tables uses, for each method and split, the FAR = 1%
threshold of that method's own impostor scores in the test split: a retrospective
comparison at equal FAR. Here the threshold is set beforehand, as a deployed system
would: for every method it is the 99th percentile of impostor scores of TRAINING
subjects at 4.20 m only --
  * methods without fitted parameters (raw features, restoration control, restorers)
    and self-calibration (which never reads labels): impostor scores of the 50
    training subjects;
  * methods fitted on labelled training pairs (proposed, WCCN, domain centring):
    5-fold cross-fitting inside the 50 training subjects (fit on 40, score the other
    10), so that no threshold score comes from subjects the model was fitted on;
then the model fitted on all 50 is applied to the 80 test subjects with that
threshold. Reported on the test subjects at 4.20 m: rank-1, CFM (wrong top-1 at or
above the threshold), TAR and the FAR actually reached.

    python run_cfm_deploy.py
Output: results/cfm_deploy.md, results/raw/cfm_deploy.json
"""
import json
import os

import numpy as np

from src.extract import load_cfg
from src.methods import WCCN, CoupledDiscriminant, Raw, fit_cv, l2n
from run_scface import ALPHAS
from run_selfcal import ALPHA, fit_pseudo, pseudo_label


def scores(m, Xg, gid, Xp, pid):
    G = l2n(m.transform_h(Xg)); P = l2n(m.transform_l(Xp))
    S = P @ G.T
    same = pid[:, None] == gid[None, :]
    return S, same


def thr_from(S, same):
    return float(np.quantile(S[~same], 0.99))


def test_metrics(S, same, gid, pid, thr):
    top = np.argmax(S, 1)
    ok = gid[top] == pid
    return {"rank1": float(ok.mean()),
            "cfm": float(((~ok) & (S[np.arange(len(S)), top] >= thr)).mean()),
            "tar": float((S[same] >= thr).mean()),
            "far": float((S[~same] >= thr).mean())}


def main():
    cfg = load_cfg("configs/paths.yaml")
    W = cfg["work_dir"]
    d = np.load(os.path.join(W, "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    XR = {}
    for t in ("none", "gfpgan", "codeformer_w0.5", "diffbir", "difface", "osdface", "interlcm"):
        f = os.path.join(W, f"restored_{t}.npz")
        if os.path.exists(f):
            XR[t] = X.copy(); XR[t][L] = np.load(f)["feats"]
    subjects = np.unique(subj)
    out = {}

    def add(name, r):
        out.setdefault(name, []).append(r)

    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        far = dist == 1
        g_tr, p_tr = tr & H, tr & L & far
        g_te, p_te = ~tr & H, ~tr & L & far
        tr_subj = np.array(sorted(train))

        def fixed(name, m, Xf):
            S, same = scores(m, Xf[g_tr], subj[g_tr], Xf[p_tr], subj[p_tr])
            thr = thr_from(S, same)
            S, same = scores(m, Xf[g_te], subj[g_te], Xf[p_te], subj[p_te])
            add(name, test_metrics(S, same, subj[g_te], subj[p_te], thr))

        def crossfit(name, fitter):
            imp = []
            parts = np.array_split(np.random.default_rng(100 + seed).permutation(tr_subj), 5)
            for va in parts:
                fit = tr & ~np.isin(subj, va); val = np.isin(subj, va)
                m = fitter(X[fit & H], subj[fit & H], X[fit & L], subj[fit & L])
                S, same = scores(m, X[val & H], subj[val & H], X[val & L & far], subj[val & L & far])
                imp.append(S[~same])
            thr = float(np.quantile(np.concatenate(imp), 0.99))
            m = fitter(X[g_tr], subj[g_tr], X[tr & L], subj[tr & L])
            S, same = scores(m, X[g_te], subj[g_te], X[p_te], subj[p_te])
            add(name, test_metrics(S, same, subj[g_te], subj[p_te], thr))

        cv = lambda make: (lambda Xh, yh, Xl, yl: fit_cv(make, ALPHAS, Xh, yh, Xl, yl, seed=seed)[0])
        fixed("Raw features", Raw(), X)
        crossfit("Domain centring only", lambda Xh, yh, Xl, yl: CoupledDiscriminant(alpha=1.0).fit(Xh, yh, Xl, yl))
        crossfit("WCCN, shrinkage by cross-validation", cv(lambda a: WCCN(alpha=a)))
        crossfit("Proposed, labelled pairs", cv(lambda a: CoupledDiscriminant(alpha=a)))
        pool = X[tr & L]
        keep, lab = pseudo_label(l2n(X[H]), subj[H], l2n(pool), 0.5)
        fixed("Self-calibration, p = 0.5", fit_pseudo(X[H], subj[H], pool, keep, lab, ALPHA, l2n(pool).mean(0)), X)
        for t, nice in (("none", "Restoration control"), ("gfpgan", "GFP-GAN"), ("codeformer_w0.5", "CodeFormer (w = 0.5)"),
                        ("diffbir", "DiffBIR v2.1"), ("difface", "DifFace"), ("osdface", "OSDFace"), ("interlcm", "InterLCM")):
            if t in XR:
                fixed(nice, Raw(), XR[t])
        print("split", seed, "done", flush=True)

    os.makedirs("results/raw", exist_ok=True)
    json.dump(out, open("results/raw/cfm_deploy.json", "w"), indent=1)
    lines = ["| Method (4.20 m, threshold from training subjects) | Rank-1 | CFM | TAR | FAR reached |", "|---|---|---|---|---|"]
    for k, runs in out.items():
        m = lambda q: 100 * np.mean([r[q] for r in runs])
        lines.append(f"| {k} | {m('rank1'):.1f} | {m('cfm'):.1f} | {m('tar'):.1f} | {m('far'):.2f} |")
    md = "\n".join(lines)
    open("results/cfm_deploy.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
