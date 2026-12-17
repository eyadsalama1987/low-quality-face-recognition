"""Statistical significance of the main SCface comparisons (exact McNemar tests).

For each split, every probe at 4.20 m is scored as top-1 correct / wrong under
two methods on the same probes; discordant pairs (b = only A right, c = only B
right) give an exact two-sided McNemar p-value. Splits are combined by summing
the discordant counts (the probes differ only through the subject split; this
pooled test is reported next to the per-split p-values). The same is done for
confident false matches (event = wrong top-1 at or above the FAR = 1% threshold).

Comparisons (same five splits as run_scface.py, landmark alignment):
  raw vs proposed; raw vs self-calibration; proposed vs self-calibration;
  same-pipeline control vs GFP-GAN; control vs CodeFormer (w = 0.5);
  buffalo_l raw vs AdaFace raw; buffalo_l + proposed vs AdaFace + proposed.
Output: results/significance.md
"""
import argparse
import os

import numpy as np
from scipy.stats import binomtest

from src.evaluate import identification, verification
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, WCCN, fit_cv, l2n
from run_scface import ALPHAS
from run_selfcal import pseudo_label, fit_pseudo, ALPHA
from run_large_gallery import distractors


def outcomes(G, gid, P, pid):
    idn = identification(G, gid, P, pid)
    thr = verification(G, gid, P, pid)["_thr@far=0.01"]
    correct = idn["_top1_correct"]
    cfm = (~correct) & (idn["_top1_score"] >= thr)
    return correct, cfm


def subject_test(a, b, sid):
    """Probes of one subject are not independent: compare the two methods on the
    number of correctly identified probes per test subject (paired over the 80
    subjects of a split; exact sign test on the subjects whose count differs, and
    the Wilcoxon signed-rank test)."""
    from scipy.stats import wilcoxon
    ids = np.unique(sid)
    da = np.array([a[sid == i].sum() for i in ids]); db = np.array([b[sid == i].sum() for i in ids])
    d = db - da
    nz = d[d != 0]
    sign = binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue if len(nz) else 1.0
    wil = wilcoxon(da, db, zero_method="wilcox").pvalue if len(nz) else 1.0
    return int((d > 0).sum()), int((d < 0).sum()), sign, wil


def mcnemar(a, b):
    """a, b: boolean outcome arrays of two methods on the same probes."""
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--adaface_work", default="/workspace/lqfr_research/work_adaface")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    W = cfg["work_dir"]
    d = np.load(os.path.join(W, "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    XA = np.load(os.path.join(a.adaface_work, "scface_feats.npz"))["feats"]
    H, L = dom == "H", dom == "L"
    XR = {t: X.copy() for t in ("none", "gfpgan", "codeformer_w0.5", "diffbir", "difface", "osdface", "interlcm")
          if os.path.exists(os.path.join(W, f"restored_{t}.npz"))}
    for t in XR:
        XR[t][L] = np.load(os.path.join(W, f"restored_{t}.npz"))["feats"]
    subjects = np.unique(subj)
    D = distractors(cfg)
    did = -1 - np.arange(len(D))

    pairs = {}
    def add(name, A, B):
        pairs.setdefault(name, []).append((A, B, sid_now[0]))
    sid_now = [None]

    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        g, p = ~tr & H, ~tr & L & (dist == 1)
        sid_now[0] = subj[p]
        def run(Xf, m):
            return outcomes(m.transform_h(Xf[g]), subj[g], m.transform_l(Xf[p]), subj[p])
        ours, _ = fit_cv(lambda x: CoupledDiscriminant(alpha=x), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        oursA, _ = fit_cv(lambda x: CoupledDiscriminant(alpha=x), ALPHAS, XA[tr & H], subj[tr & H], XA[tr & L], subj[tr & L], seed=seed)
        pool = X[tr & L]
        keep, lab = pseudo_label(l2n(X[H]), subj[H], l2n(pool), 0.5)
        sc = fit_pseudo(X[H], subj[H], pool, keep, lab, ALPHA, l2n(pool).mean(0))
        raw, prop, scal = run(X, Raw()), run(X, ours), run(X, sc)
        ctrl, gfp, cf = run(XR["none"], Raw()), run(XR["gfpgan"], Raw()), run(XR["codeformer_w0.5"], Raw())
        rawA, propA = run(XA, Raw()), run(XA, oursA)
        add("Raw features vs proposed", raw, prop)
        add("Raw features vs self-calibration", raw, scal)
        add("Self-calibration vs proposed (labelled)", scal, prop)
        add("Restoration control vs GFP-GAN", ctrl, gfp)
        add("Restoration control vs CodeFormer (w = 0.5)", ctrl, cf)
        for t, nice in (("diffbir", "DiffBIR"), ("difface", "DifFace"), ("osdface", "OSDFace"), ("interlcm", "InterLCM")):
            if t in XR:
                add(f"Restoration control vs {nice}", ctrl, run(XR[t], Raw()))
        # WCCN (same shrinkage grid and cross-validation) against the proposed projections,
        # in the 80-identity gallery and with all 3,743 distractors added
        wc, _ = fit_cv(lambda x: WCCN(alpha=x), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        used = np.isin(subj[H], lab[keep])
        scw = WCCN(alpha=ALPHA).fit(X[H][used], subj[H][used], pool[keep], lab[keep])
        add("WCCN vs proposed", run(X, wc), prop)
        add("Self-calibrated WCCN vs self-calibration (proposed)", run(X, scw), scal)
        Gall, gall_id = np.vstack([X[H], D]), np.concatenate([subj[H], did])
        kd, ld = pseudo_label(l2n(Gall), gall_id, l2n(pool), 0.5)
        scd = fit_pseudo(Gall, gall_id, pool, kd, ld, ALPHA, l2n(pool).mean(0))
        usedd = np.isin(gall_id, ld[kd])
        scdw = WCCN(alpha=ALPHA).fit(Gall[usedd], gall_id[usedd], pool[kd], ld[kd])
        def run_big(m):
            return outcomes(m.transform_h(np.vstack([X[g], D])), np.concatenate([subj[g], did]), m.transform_l(X[p]), subj[p])
        rawB, propB = run_big(Raw()), run_big(ours)
        add("3,823 identities: raw features vs proposed", rawB, propB)
        add("3,823 identities: WCCN vs proposed", run_big(wc), propB)
        add("3,823 identities: self-calibrated WCCN vs self-calibration (proposed)", run_big(scdw), run_big(scd))
        add("buffalo_l raw vs AdaFace raw", raw, rawA)
        add("buffalo_l + proposed vs AdaFace + proposed", prop, propA)
        print("split", seed, "done", flush=True)

    perc = {}
    lines = ["| Comparison (A vs B), 4.20 m | Rank-1: only A / only B correct (5 splits) | p (pooled) | p per split (min–max) | "
             "CFM: only A / only B (5 splits) | p (pooled) | Subjects: B better / A better (5 splits) | "
             "Subject-level sign test p per split (min–max) | Subject-level Wilcoxon p per split (min–max) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, runs in pairs.items():
        r = [mcnemar(A[0], B[0]) for A, B, _ in runs]
        c = [mcnemar(A[1], B[1]) for A, B, _ in runs]
        st = [subject_test(A[0], B[0], sid) for A, B, sid in runs]
        R = mcnemar(np.concatenate([A[0] for A, _, _ in runs]), np.concatenate([B[0] for _, B, _ in runs]))
        Cc = mcnemar(np.concatenate([A[1] for A, _, _ in runs]), np.concatenate([B[1] for _, B, _ in runs]))
        ps = [x[2] for x in r]
        perc.setdefault(name, {})['mcnemar'] = ps; perc[name]['sign'] = [x[2] for x in st]; perc[name]['wilcoxon'] = [x[3] for x in st]; perc[name]['subj'] = [x[:2] for x in st]
        lines.append(f"| {name} | {R[0]} / {R[1]} | {R[2]:.2g} | {min(ps):.2g}–{max(ps):.2g} | {Cc[0]} / {Cc[1]} | {Cc[2]:.2g} | "
                     f"{sum(x[0] for x in st)} / {sum(x[1] for x in st)} | {min(x[2] for x in st):.2g}–{max(x[2] for x in st):.2g} | "
                     f"{min(x[3] for x in st):.2g}–{max(x[3] for x in st):.2g} |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    open("results/significance.md", "w", encoding="utf-8").write(md + "\n")
    import json; json.dump(perc, open("results/raw/significance_per_split.json", "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
