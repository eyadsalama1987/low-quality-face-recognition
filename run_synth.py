"""Can the projections be learned WITHOUT any labelled surveillance image?

W is fitted on (clear mugshot, synthetically degraded mugshot) pairs of the
training subjects (src/synth.py). The probe mean m_L is taken from:
  * synthetic      : the synthetic probes (no surveillance image at all)
  * unlabelled real: real surveillance images of the TRAINING subjects, with
                     their identities ignored (any street footage would do)
  * test probes    : the test probes themselves, unlabelled (transductive;
                     in practice: the queries collected by the system)
alpha is chosen by inner CV on the synthetic data only.
Same 5 splits as run_scface.py; references: raw features and the proposed
method fitted on real labelled pairs.
Results -> results/scface_synth.md
"""
import argparse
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
    ap.add_argument("--synth", default="scface_synth.npz")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    X, subj, dom, dist = d["feats"], d["subject"], d["domain"], d["dist"]
    H, L = dom == "H", dom == "L"
    sy = np.load(os.path.join(cfg["work_dir"], a.synth))
    SY, Ssub = sy["feats"], sy["subject"]
    subjects = np.unique(subj)

    table = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, a.n_train, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        str_ = np.array([s in train for s in Ssub])

        real, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                         X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=seed)
        syn, al = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS,
                         X[tr & H], subj[tr & H], SY[str_], Ssub[str_], seed=seed)
        variants = [("InsightFace only", Raw(), None),
                    ("Proposed, real labelled pairs", real, None),
                    ("Synthetic pairs, m_L synthetic", syn, None),
                    ("Synthetic pairs, m_L from unlabelled real (train subjects)", syn,
                     l2n(X[tr & L]).mean(0)),
                    ("Synthetic pairs, m_L from unlabelled test probes", syn,
                     l2n(X[~tr & L]).mean(0))]
        for name, m, ml in variants:
            G = m.transform_h(X[~tr & H])
            for dd in (1, 2, 3, 0):
                sel = ~tr & L & ((dist == dd) if dd else True)
                if ml is None:
                    P = m.transform_l(X[sel])
                else:
                    P = l2n((l2n(X[sel]) - ml) @ m.W)
                r = evaluate(G, subj[~tr & H], P, subj[sel])
                r.pop("_roc")
                table.setdefault((dd, name), []).append(r)
        print("split", seed, "alpha (synthetic CV):", al, flush=True)

    from src.raw import dump_raw
    dump_raw("scface_synth", table)
    keys = ["rank1", "eer", "tar@far=0.01", "confident_false_match@far=0.01"]
    lines = ["| Distance | Method | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    order = [v[0] for v in variants]
    for (dd, name), runs in sorted(table.items(), key=lambda kv: (kv[0][0] == 0, kv[0][0], order.index(kv[0][1]))):
        cells = [f"{np.mean([r[x] for r in runs]):.3f} ± {np.std([r[x] for r in runs]):.3f}" for x in keys]
        lines.append(f"| {DIST_NAME[dd]} | {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    tag = os.path.splitext(a.synth)[0].replace("scface_", "")
    with open(f"results/scface_{tag}.md", "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
