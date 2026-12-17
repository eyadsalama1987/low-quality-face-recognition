"""SCface at 4.20 m with thousands of distractor identities in the gallery.

The 80 test mugshots of each split are joined by D distractor photographs of
other people: one image per XQLFW (LFW) identity, the one with the highest
official quality score, none of whom is in SCface. The distractors belong to
the gallery domain, so the proposed projection maps them with P_H. Compared,
on the same five splits as everywhere else: raw features, the proposed
projections (fitted on the 50 training subjects only, as before),
self-calibration whose pseudo-labels are now chosen among all 130 SCface
mugshots AND the distractors, the same-pipeline restoration control and the
four restorers, and probes fused from three cameras (all 3-of-5 subsets).
Reported: rank-1 and rank-10 identification and confident false matches at
FAR = 1% (threshold from the scores of this gallery), plus the precision of
the self-calibration pseudo-labels.

    python run_large_gallery.py
Output: results/large_gallery.md, results/raw/large_gallery.json
"""
import argparse
import itertools
import json
import os

import numpy as np

from src import datasets
from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import CoupledDiscriminant, Raw, fit_cv, l2n
from run_scface import ALPHAS
from run_selfcal import ALPHA, pseudo_label, fit_pseudo
from run_xqlfw import read_scores

C = "confident_false_match@far=0.01"
TAGS = [("none", "Restoration control"), ("gfpgan", "GFP-GAN"), ("codeformer_w0.5", "CodeFormer (w = 0.5)"),
        ("diffbir", "DiffBIR v2.1"), ("difface", "DifFace"),
        ("osdface", "OSDFace"), ("interlcm", "InterLCM")]


def distractors(cfg):
    xq = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    best = {}
    for i, p in enumerate(xq["paths"]):
        name = os.path.basename(str(p))
        who = name.rsplit("_", 1)[0]
        if who not in best or q[name] > q[os.path.basename(str(xq["paths"][best[who]]))]:
            best[who] = i
    idx = np.array(sorted(best.values()))
    return xq["feats"][idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist, cam = d["feats"], d["subject"], d["domain"], d["dist"], None
    S = datasets.scface(cfg["scface_root"])
    cam = np.array([s["cam"] or 0 for s in S])
    H, L = dom == "H", dom == "L"
    XR = {}
    for t, _ in TAGS:
        f = os.path.join(cfg["work_dir"], f"restored_{t}.npz")
        if os.path.exists(f):
            XR[t] = X.copy(); XR[t][L] = np.load(f)["feats"]
    D = distractors(cfg)
    rng0 = np.random.default_rng(123)
    perm = rng0.permutation(len(D))
    sizes = [0, 1000, len(D)]
    did = -1 - np.arange(len(D))                      # distractor identities: negative, unique
    subjects = np.unique(subj)
    table, prec = {}, []

    def rec(name, size, r):
        table.setdefault(f"{name} | {size}", []).append({"rank1": r["rank1"], "rank10": r["rank10"], "cfm": r[C]})

    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        g, p = ~tr & H, ~tr & L & (dist == 1)
        ours, _ = fit_cv(lambda x: CoupledDiscriminant(alpha=x), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        # self-calibration: pseudo-labels among all 130 mugshots + all distractors
        pool = X[tr & L]
        Gall, gall_id = np.vstack([X[H], D]), np.concatenate([subj[H], did])
        keep, lab = pseudo_label(l2n(Gall), gall_id, l2n(pool), 0.5)
        prec.append(float((lab[keep] == subj[tr & L][keep]).mean()))
        sc = fit_pseudo(Gall, gall_id, pool, keep, lab, ALPHA, l2n(pool).mean(0))
        # fused probes: every 3-of-5 camera subset of each test subject at 4.20 m
        rows = {}
        for i in np.where(p)[0]:
            rows.setdefault(subj[i], []).append(i)
        combos = [(s_, c) for s_, r in rows.items() for c in itertools.combinations(sorted(r), 3)]
        for size in sizes:
            Dd, dd_id = D[perm[:size]], did[perm[:size]]
            def run(m, Xf, fused=False):
                Gm = m.transform_h(np.vstack([Xf[g], Dd])) if size else m.transform_h(Xf[g])
                gid = np.concatenate([subj[g], dd_id]) if size else subj[g]
                if fused:
                    Pm = l2n(m.transform_l(Xf))
                    P = l2n(np.stack([Pm[list(c)].mean(0) for _, c in combos]))
                    return evaluate(Gm, gid, P, np.array([s_ for s_, _ in combos]))
                return evaluate(Gm, gid, m.transform_l(Xf[p]), subj[p])
            rec("Raw features", size, run(Raw(), X))
            rec("Proposed, labelled pairs", size, run(ours, X))
            rec("Self-calibration, pseudo-labels among distractors", size, run(sc, X))
            rec("Raw features, 3 images fused", size, run(Raw(), X, True))
            rec("Proposed, 3 images fused", size, run(ours, X, True))
            for t, nice in TAGS:
                if t in XR:
                    rec(nice, size, run(Raw(), XR[t]))
        print("split", seed, "done", flush=True)

    os.makedirs("results/raw", exist_ok=True)
    json.dump({"table": table, "selfcal_precision": prec, "n_distractors": len(D), "sizes": sizes},
              open("results/raw/large_gallery.json", "w"), indent=1)
    lines = [f"Distractors: {len(D)} XQLFW identities (best-quality image each). Self-calibration pseudo-label "
             f"precision with distractors: {100 * np.mean(prec):.1f}% (min {100 * min(prec):.1f}%).", "",
             "| Method | Gallery size | Rank-1 | Rank-10 | CFM |", "|---|---|---|---|---|"]
    for key, runs in table.items():
        name, size = key.rsplit(" | ", 1)
        mean = lambda k: 100 * np.mean([r[k] for r in runs])
        lines.append(f"| {name} | {80 + int(size)} | {mean('rank1'):.1f} | {mean('rank10'):.1f} | {mean('cfm'):.1f} |")
    md = "\n".join(lines)
    open("results/large_gallery.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
