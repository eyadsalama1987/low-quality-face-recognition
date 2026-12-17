"""SCface experiment: train subspaces on 50 subjects, test on the other 80.

Gallery = one frontal mugshot per test subject (H).
Probes  = surveillance frames of test subjects (L), reported per distance.
Results -> results/scface_results.md (numbers only, no images).
"""
import argparse
import json
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, PCAWhiten, JointLDA, CoupledLDA, CoupledDiscriminant, fit_cv

ALPHAS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]

DIST_NAME = {1: "far (4.20 m)", 2: "middle (2.60 m)", 3: "close (1.00 m)", 0: "all distances"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5, help="random subject splits to average")
    ap.add_argument("--feats", default="feats", help="feats (landmark-aligned) or feats_detector")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d[a.feats], d["subject"], d["domain"], d["dist"]
    subjects = np.unique(subj)

    methods = lambda: [Raw(), PCAWhiten(), JointLDA(), CoupledLDA(coupling=1.0),
                       CoupledDiscriminant(alpha=1.0), "ours"]
    table = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        H, L = dom == "H", dom == "L"
        chosen = []
        for m in methods():
            if m == "ours":
                m, alpha = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                                  X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
                chosen.append(alpha)
                label = m.name
            else:
                label = m.name
                if isinstance(m, CoupledLDA):
                    label = "Coupled LDA, reduced dims (first version)"
                if isinstance(m, CoupledDiscriminant):
                    label = "Domain centering only (ours, a = 1)"
                m.fit(X[tr & H], subj[tr & H], X[tr & L], subj[tr & L])
            G = m.transform_h(X[~tr & H])
            for dd in (1, 2, 3, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                r = evaluate(G, subj[~tr & H], m.transform_l(X[sel]), subj[sel])
                r.pop("_roc")
                table.setdefault((label, dd), []).append(r)

        print("split", seed, "chosen alpha:", chosen)
    os.makedirs("results", exist_ok=True)
    from src.raw import dump_raw
    dump_raw("scface_results", table)
    keys = ["rank1", "rank5", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    lines = ["| Method | Distance | " + " | ".join(keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for (label, dd), runs in table.items():
        cells = [f"{np.mean([r[k] for r in runs]):.3f} ± {np.std([r[k] for r in runs]):.3f}" for k in keys]
        lines.append(f"| {label} | {DIST_NAME[dd]} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    with open(f"results/scface_results_{a.feats}.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
