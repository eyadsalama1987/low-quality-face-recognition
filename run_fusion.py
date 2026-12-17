"""Multi-shot fusion on SCface: several surveillance images of the same person.

For every test subject and distance, k of the 5 cameras (all C(5,k) subsets)
are combined into one probe by averaging their L2-normalised projected
features (template averaging), then re-normalising. Same 5 splits and
50 / 80 subject division as run_scface.py; the projections are not refitted.
Results -> results/scface_fusion.md
"""
import argparse
import itertools
import os

import numpy as np

from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv, l2n
from run_scface import ALPHAS, DIST_NAME


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, cam, dist = d["feats"], d["subject"], d["domain"], d["cam"], d["dist"]
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)

    table = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        ours, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                         X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        for name, m in (("InsightFace only", Raw()), ("Proposed", ours)):
            G = m.transform_h(X[~tr & H])
            gid = subj[~tr & H]
            for dd in (1, 2, 3):
                sel = ~tr & L & (dist == dd)
                P, ps, pc = m.transform_l(X[sel]), subj[sel], cam[sel]
                for k in range(1, 6):
                    feats, ids = [], []
                    for s in np.unique(ps):
                        rows = {c: i for i, c in enumerate(pc) if ps[i] == s}
                        for combo in itertools.combinations(sorted(rows), k):
                            feats.append(P[[rows[c] for c in combo]].mean(0))
                            ids.append(s)
                    r = evaluate(G, gid, l2n(np.array(feats)), np.array(ids))
                    r.pop("_roc")
                    table.setdefault((dd, k, name), []).append(r)
        print("split", seed, "done", flush=True)

    from src.raw import dump_raw
    dump_raw("scface_fusion", table)
    keys = ["rank1", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    lines = ["| Distance | Images fused | Method | " + " | ".join(keys) + " |",
             "|---|---|---|" + "---|" * len(keys)]
    for (dd, k, name), runs in sorted(table.items()):
        cells = [f"{np.mean([r[x] for r in runs]):.3f} ± {np.std([r[x] for r in runs]):.3f}" for x in keys]
        lines.append(f"| {DIST_NAME[dd]} | {k} | {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/scface_fusion.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
