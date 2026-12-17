"""How much does self-calibration rely on easy images, and what do wrong
pseudo-labels cost? (same five splits as run_selfcal.py, p = 0.5, alpha = 0.7)

  * composition of the kept (most confident) half of the unlabelled pool by
    distance, and pseudo-label precision per distance;
  * a pool of 4.20 m images only (the hardest case): precision and test rank-1;
  * wrong pseudo-labels injected on purpose: 10%, 20% and 40% of the kept
    labels replaced by a random other gallery identity; test rank-1 and CFM
    at 4.20 m (FAR = 1% threshold of the test split, as in the main tables).

    python run_selfcal_check.py
Output: results/selfcal_check.md, results/raw/selfcal_check.json
"""
import json
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import l2n
from run_selfcal import ALPHA, fit_pseudo, pseudo_label

C = "confident_false_match@far=0.01"


def main():
    cfg = load_cfg("configs/paths.yaml")
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)
    out = {"composition": [], "precision_by_dist": [], "far_pool": [], "noise": {}}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        g_te, p_te = ~tr & H, ~tr & L & (dist == 1)

        def test(m):
            r = evaluate(m.transform_h(X[g_te]), subj[g_te], m.transform_l(X[p_te]), subj[p_te])
            return {"rank1": r["rank1"], "cfm": r[C]}

        pool_m = tr & L
        pool, pd, ps = X[pool_m], dist[pool_m], subj[pool_m]
        keep, lab = pseudo_label(l2n(X[H]), subj[H], l2n(pool), 0.5)
        out["composition"].append({int(k): int((keep & (pd == k)).sum()) for k in (1, 2, 3)})
        out["precision_by_dist"].append({int(k): float((lab[keep & (pd == k)] == ps[keep & (pd == k)]).mean())
                                         if (keep & (pd == k)).any() else None for k in (1, 2, 3)})
        # pool of far images only
        fm = pd == 1
        k2, l2 = pseudo_label(l2n(X[H]), subj[H], l2n(pool[fm]), 0.5)
        m2 = fit_pseudo(X[H], subj[H], pool[fm], k2, l2, ALPHA, l2n(pool[fm]).mean(0))
        out["far_pool"].append(dict(test(m2), precision=float((l2[k2] == ps[fm][k2]).mean())))
        # injected wrong labels
        ids = np.unique(subj[H])
        for frac in (0.0, 0.1, 0.2, 0.4):
            lab_n = lab.copy()
            idx = np.where(keep)[0]
            bad = np.random.default_rng(1000 + seed).choice(idx, int(round(frac * len(idx))), replace=False)
            for i in bad:
                choices = ids[ids != lab[i]]
                lab_n[i] = choices[np.random.default_rng(i + seed).integers(len(choices))]
            m = fit_pseudo(X[H], subj[H], pool, keep, lab_n, ALPHA, l2n(pool).mean(0))
            out["noise"].setdefault(str(frac), []).append(test(m))
        print("split", seed, "done", flush=True)

    os.makedirs("results/raw", exist_ok=True)
    json.dump(out, open("results/raw/selfcal_check.json", "w"), indent=1)
    comp = {k: np.mean([c[k] for c in out["composition"]]) for k in (1, 2, 3)}
    prec = {k: np.mean([p[k] for p in out["precision_by_dist"] if p[k] is not None]) for k in (1, 2, 3)}
    lines = ["Kept half of the pool (p = 0.5), mean over splits: "
             + ", ".join(f"{n}: {comp[k]:.0f} images, precision {100 * prec[k]:.1f}%"
                         for k, n in ((1, "4.20 m"), (2, "2.60 m"), (3, "1.00 m"))),
             "",
             "Pool of 4.20 m images only: precision {:.1f}%, test rank-1 {:.1f}%, CFM {:.1f}%".format(
                 100 * np.mean([r["precision"] for r in out["far_pool"]]),
                 100 * np.mean([r["rank1"] for r in out["far_pool"]]),
                 100 * np.mean([r["cfm"] for r in out["far_pool"]])),
             "", "| Wrong pseudo-labels injected | Rank-1, 4.20 m | CFM, 4.20 m |", "|---|---|---|"]
    for frac, runs in out["noise"].items():
        lines.append(f"| {100 * float(frac):.0f}% | {100 * np.mean([r['rank1'] for r in runs]):.1f} | "
                     f"{100 * np.mean([r['cfm'] for r in runs]):.1f} |")
    md = "\n".join(lines)
    open("results/selfcal_check.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
