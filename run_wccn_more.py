"""WCCN in the settings where the paper so far reported only the proposed projections.

Same five SCface splits, extractor, alignment and evaluation as everywhere else.
WCCN (one global mean, pooled within-class scatter, same shrinkage grid chosen by
the same inner cross-validation; src.methods.WCCN) is compared, row by row, with
the raw features and the proposed projections in:

  A. SCface, all distances: labelled pairs, and SELF-CALIBRATED WCCN (the same
     pseudo-labels as run_selfcal.py: p = 0.5 most confident pool images, alpha 0.7
     fixed), plus the pseudo-labels chosen among the 4.20 m images only.
  B. SCface 4.20 m with 1,000 and 3,743 distractor identities (run_large_gallery.py):
     labelled, self-calibrated among all mugshots + distractors, 3 images fused.
  C. XQLFW, fitted on all 130 SCface subjects (run_xqlfw.py protocol).

Works for any feature set through --config (buffalo_l, AdaFace, detector alignment).

    python run_wccn_more.py [--config configs/paths.yaml] [--tag buffalo_l]
Output: results/wccn_more_<tag>.md, results/raw/wccn_more_<tag>.json
"""
import argparse
import itertools
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src import datasets
from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import CoupledDiscriminant, Raw, WCCN, fit_cv, l2n
from run_scface import ALPHAS
from run_selfcal import ALPHA, pseudo_label, fit_pseudo
from run_xqlfw import read_scores, fold_accuracy
from run_large_gallery import distractors

C = "confident_false_match@far=0.01"
FRAC = 0.5


def wccn_pseudo(Xg, gid, Xpool, keep, lab, alpha):
    """WCCN fitted on the pseudo-labelled pairs only (gallery photos of the
    pseudo-identities + the kept pool images); no true label is read."""
    used = np.isin(gid, lab[keep])
    return WCCN(alpha=alpha).fit(Xg[used], gid[used], Xpool[keep], lab[keep])


def part_a_b(X, subj, dom, dist, D, out):
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)
    did = -1 - np.arange(len(D)) if D is not None else None
    perm = np.random.default_rng(123).permutation(len(D)) if D is not None else None
    sizes = [0, 1000, len(D)] if D is not None else [0]
    A, B, prec = {}, {}, {}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        pool, pool_true, pool_dist = X[tr & L], subj[tr & L], dist[tr & L]
        ml = l2n(pool).mean(0)
        Xg, gid = X[H], subj[H]
        ours, a_o = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, X[tr & H], subj[tr & H], pool, pool_true, seed=seed)
        wc, a_w = fit_cv(lambda g: WCCN(alpha=g), ALPHAS, X[tr & H], subj[tr & H], pool, pool_true, seed=seed)
        keep, lab = pseudo_label(l2n(Xg), gid, l2n(pool), FRAC)
        prec.setdefault("all distances", []).append(float((lab == pool_true)[keep].mean()))
        sc_o = fit_pseudo(Xg, gid, pool, keep, lab, ALPHA, ml)
        sc_w = wccn_pseudo(Xg, gid, pool, keep, lab, ALPHA)
        far = pool_dist == 1                                   # pseudo-labels from 4.20 m images only
        kf, lf = pseudo_label(l2n(Xg), gid, l2n(pool[far]), FRAC)
        prec.setdefault("4.20 m only", []).append(float((lf == pool_true[far])[kf].mean()))
        scf_o = fit_pseudo(Xg, gid, pool[far], kf, lf, ALPHA, l2n(pool[far]).mean(0))
        scf_w = wccn_pseudo(Xg, gid, pool[far], kf, lf, ALPHA)
        models = [("Raw features", Raw()), (f"Proposed, labelled pairs", ours), ("WCCN, labelled pairs", wc),
                  ("Self-calibration, proposed", sc_o), ("Self-calibration, WCCN", sc_w),
                  ("Self-calibration (4.20 m pool), proposed", scf_o), ("Self-calibration (4.20 m pool), WCCN", scf_w)]
        for name, m in models:
            G = m.transform_h(X[~tr & H])
            for dd in (1, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                r = evaluate(G, subj[~tr & H], m.transform_l(X[sel]), subj[sel])
                A.setdefault(f"{name} | {'4.20 m' if dd else 'all'}", []).append(
                    {"rank1": r["rank1"], "eer": r["eer"], "cfm": r[C]})
        A.setdefault("alpha selected (proposed / WCCN)", []).append([a_o, a_w])
        if D is not None:
            g, p = ~tr & H, ~tr & L & (dist == 1)
            Gall, gall_id = np.vstack([X[H], D]), np.concatenate([subj[H], did])
            kd, ld = pseudo_label(l2n(Gall), gall_id, l2n(pool), FRAC)
            prec.setdefault("among distractors", []).append(float((ld == pool_true)[kd].mean()))
            scd_o = fit_pseudo(Gall, gall_id, pool, kd, ld, ALPHA, ml)
            scd_w = wccn_pseudo(Gall, gall_id, pool, kd, ld, ALPHA)
            rows = {}
            for i in np.where(p)[0]:
                rows.setdefault(subj[i], []).append(i)
            combos = [(s_, c) for s_, r in rows.items() for c in itertools.combinations(sorted(r), 3)]
            for size in sizes:
                Dd, dd_id = D[perm[:size]], did[perm[:size]]

                def run(m, fused=False):
                    Gm = m.transform_h(np.vstack([X[g], Dd])) if size else m.transform_h(X[g])
                    gidm = np.concatenate([subj[g], dd_id]) if size else subj[g]
                    if fused:
                        Pm = l2n(m.transform_l(X))
                        P = l2n(np.stack([Pm[list(c)].mean(0) for _, c in combos]))
                        return evaluate(Gm, gidm, P, np.array([s_ for s_, _ in combos]))
                    return evaluate(Gm, gidm, m.transform_l(X[p]), subj[p])
                for name, m, fused in [("Raw features", Raw(), False), ("Proposed, labelled pairs", ours, False),
                                       ("WCCN, labelled pairs", wc, False),
                                       ("Self-calibration among distractors, proposed", scd_o, False),
                                       ("Self-calibration among distractors, WCCN", scd_w, False),
                                       ("Proposed, 3 images fused", ours, True), ("WCCN, 3 images fused", wc, True)]:
                    r = run(m, fused)
                    B.setdefault(f"{name} | {80 + size}", []).append({"rank1": r["rank1"], "rank10": r["rank10"], "cfm": r[C]})
        print("split", seed, "done", flush=True)
    out["A"], out["B"], out["pseudo_label_precision"] = A, B, prec


def part_c(cfg, X, subj, dom, out):
    H, L = dom == "H", dom == "L"
    xq = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    row = {os.path.basename(str(p)): i for i, p in enumerate(xq["paths"])}
    F = xq["feats"]
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    ia, ib, y, qa, qb = [], [], [], [], []
    for pa, pb, same in pairs:
        na, nb = os.path.basename(pa), os.path.basename(pb)
        ia.append(row[na]); ib.append(row[nb]); y.append(same); qa.append(q[na]); qb.append(q[nb])
    ia, ib, y, qa, qb = map(np.array, (ia, ib, y, qa, qb))
    low, high = np.where(qa <= qb, ia, ib), np.where(qa <= qb, ib, ia)
    ours, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, X[H], subj[H], X[L], subj[L], seed=0)
    wc, aw = fit_cv(lambda g: WCCN(alpha=g), ALPHAS, X[H], subj[H], X[L], subj[L], seed=0)
    res = {}
    for name, m in [("Raw features", Raw()), ("Proposed", ours), (f"WCCN (alpha {aw:g})", wc)]:
        s = np.sum(m.transform_h(F[high]) * m.transform_l(F[low]), axis=1)
        acc = fold_accuracy(s, y)
        fpr, tpr, _ = roc_curve(y, s)
        tar = tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]
        res[name] = {"acc_mean": float(acc.mean()), "acc_ci95": float(2.262 * acc.std(ddof=1) / np.sqrt(len(acc))),
                     "auc": float(roc_auc_score(y, s)), "tar@far=0.01": float(tar)}
        print("XQLFW", name, res[name], flush=True)
    out["C"] = res


def ci(v):
    v = np.asarray(v, float)
    return 100 * v.mean(), 100 * 2.776 * v.std(ddof=1) / np.sqrt(len(v))   # t(0.975, 4) for 5 splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--tag", default="buffalo_l")
    ap.add_argument("--no-gallery", action="store_true", help="skip part B (no XQLFW distractors available)")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    has_xq = os.path.exists(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    D = distractors(cfg) if (has_xq and not a.no_gallery) else None
    out = {"tag": a.tag}
    part_a_b(X, subj, dom, dist, D, out)
    if has_xq:
        part_c(cfg, X, subj, dom, out)
    os.makedirs("results/raw", exist_ok=True)
    json.dump(out, open(f"results/raw/wccn_more_{a.tag}.json", "w"), indent=1)

    L_ = [f"# WCCN beside the proposed projections ({a.tag})", "",
          "Pseudo-label precision: " + ", ".join(f"{k} {100 * np.mean(v):.1f}% (min {100 * min(v):.1f}%)"
                                                 for k, v in out["pseudo_label_precision"].items()), "",
          "## A. SCface (mean ± 95% CI over 5 splits)", "", "| Method | Probes | Rank-1 | EER | CFM |", "|---|---|---|---|---|"]
    for key, runs in out["A"].items():
        if key.startswith("alpha"):
            continue
        name, pr = key.rsplit(" | ", 1)
        cells = [ci([r[k] for r in runs]) for k in ("rank1", "eer", "cfm")]
        L_.append(f"| {name} | {pr} | " + " | ".join(f"{m:.1f} ± {h:.1f}" for m, h in cells) + " |")
    L_.append("")
    L_.append("alpha selected per split (proposed / WCCN): " + "; ".join(f"{x[0]:g}/{x[1]:g}" for x in out["A"]["alpha selected (proposed / WCCN)"]))
    if out["B"]:
        L_ += ["", "## B. SCface 4.20 m with distractors", "", "| Method | Gallery | Rank-1 | Rank-10 | CFM |", "|---|---|---|---|---|"]
        for key, runs in out["B"].items():
            name, size = key.rsplit(" | ", 1)
            cells = [ci([r[k] for r in runs]) for k in ("rank1", "rank10", "cfm")]
            L_.append(f"| {name} | {size} | " + " | ".join(f"{m:.1f} ± {h:.1f}" for m, h in cells) + " |")
    if "C" in out:
        L_ += ["", "## C. XQLFW (fitted on SCface)", "", "| Method | Accuracy | AUC | TAR@FAR=1% |", "|---|---|---|---|"]
        for name, r in out["C"].items():
            L_.append(f"| {name} | {100 * r['acc_mean']:.2f} ± {100 * r['acc_ci95']:.2f} | {100 * r['auc']:.2f} | {100 * r['tar@far=0.01']:.2f} |")
    md = "\n".join(L_)
    open(f"results/wccn_more_{a.tag}.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
