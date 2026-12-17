"""FRMDB: frontal mugshot gallery vs real surveillance-camera probes.

67 subjects; 10 random subject splits of 27 training / 40 test subjects.
Gallery = frontal mugshots (Img_33) of the test subjects; probes = their
surveillance face crops, reported for all cameras, the five 352x288 cameras
(subjects 001-039) and the three HD cameras (040-067).
Methods: raw features; domain centring; proposed (alpha by inner CV on the
training subjects); self-calibration (unlabelled training probes, pseudo-labels
among all 67 mugshots, p = 0.5); proposed fitted on all 130 SCface subjects and
applied unchanged (transfer); multi-image probes (all cameras of a subject averaged).
Both extractors (buffalo_l, AdaFace IR-101).
Output: results/frmdb.md, results/raw/frmdb.json
"""
import argparse
import json
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv, l2n
from src.raw import ci95
from run_scface import ALPHAS
from run_selfcal import pseudo_label, fit_pseudo, ALPHA

C = "confident_false_match@far=0.01"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--adaface_work", default="/workspace/lqfr_research/work_adaface")
    ap.add_argument("--splits", type=int, default=10)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "frmdb_feats.npz"))
    subj, kind = d["subject"], d["kind"]
    H, L = kind == "gallery", kind == "probe"
    subjects = np.unique(subj[H])
    table = {}
    for model in ("buffalo", "adaface"):
        X = d[f"feats_{model}"]
        sc = np.load(os.path.join(cfg["work_dir"] if model == "buffalo" else a.adaface_work, "scface_feats.npz"))
        SX, Ss, Sd = sc["feats"], sc["subject"], sc["domain"]
        transfer, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                             SX[Sd == "H"], Ss[Sd == "H"], SX[Sd == "L"], Ss[Sd == "L"], seed=0)
        for seed in range(a.splits):
            rng = np.random.default_rng(seed)
            train = set(rng.choice(subjects, 27, replace=False).tolist())
            tr = np.array([s in train for s in subj])
            ours, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                             X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
            cent = CoupledDiscriminant(alpha=1.0).fit(X[tr & H], subj[tr & H], X[tr & L], subj[tr & L])
            pool = X[tr & L]
            keep, lab = pseudo_label(l2n(X[H]), subj[H], l2n(pool), 0.5)
            selfc = fit_pseudo(X[H], subj[H], pool, keep, lab, ALPHA, l2n(pool).mean(0))
            methods = [("Raw features", Raw()), ("Domain centring only", cent),
                       ("Proposed, labelled FRMDB pairs", ours), ("Self-calibration, p = 0.5", selfc),
                       ("Proposed, fitted on SCface (transfer)", transfer)]
            g = ~tr & H
            for name, m in methods:
                G = m.transform_h(X[g])
                for grp, sel in (("all cameras", ~tr & L), ("352x288 cameras (001-039)", ~tr & L & (subj <= 39)),
                                 ("HD cameras (040-067)", ~tr & L & (subj >= 40))):
                    r = evaluate(G, subj[g], m.transform_l(X[sel]), subj[sel]); r.pop("_roc")
                    table.setdefault(f"{model} | {grp} | {name}", []).append({"rank1": r["rank1"], "cfm": r[C]})
                if name in ("Raw features", "Proposed, labelled FRMDB pairs", "Self-calibration, p = 0.5"):
                    P = m.transform_l(X[~tr & L]); ps = subj[~tr & L]
                    F = np.stack([P[ps == s].mean(0) for s in np.unique(ps)])
                    r = evaluate(G, subj[g], l2n(F), np.unique(ps)); r.pop("_roc")
                    table.setdefault(f"{model} | all cameras fused per subject | {name}", []).append(
                        {"rank1": r["rank1"], "cfm": r[C]})
            print(model, "split", seed, flush=True)

    os.makedirs("results/raw", exist_ok=True)
    json.dump(table, open("results/raw/frmdb.json", "w"), indent=1)
    lines = ["| Extractor | Probes | Method | Rank-1 (mean ± 95% CI) | CFM |", "|---|---|---|---|---|"]
    for key, runs in table.items():
        model, grp, name = key.split(" | ")
        m1, h1 = ci95([r["rank1"] for r in runs]); m2, h2 = ci95([r["cfm"] for r in runs])
        lines.append(f"| {model} | {grp} | {name} | {100 * m1:.1f} ± {100 * h1:.1f} | {100 * m2:.1f} ± {100 * h2:.1f} |")
    md = "\n".join(lines)
    open("results/frmdb.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
