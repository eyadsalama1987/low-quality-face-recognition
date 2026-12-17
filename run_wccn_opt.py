"""Supervisor's WCCN optimisation suggestions, applied to BOTH WCCN and the proposed
coupled projections, same protocol as the paper (SCface, 4.20 m probes, five
subject-disjoint splits 50/80, seeds 0-4, buffalo_l landmark-aligned features,
CFM at the exact FAR = 1% threshold of src/evaluate.py).

Variants
  base          : as in the paper (alpha by 5-fold CV over training subjects)
  power         : signed square root sign(x)*sqrt(|x|) of the raw features, then the same pipeline
  ledoit-wolf   : alpha from the Ledoit-Wolf shrinkage of the within-class residuals (no CV)
  oas           : alpha from the OAS shrinkage of the same residuals (no CV)
  pca-k         : PCA (fitted on training features of both domains) to k dims, then the method
  lda->wccn     : LDA (C-1 = 49 dims) then WCCN / proposed on the LDA outputs
    python run_wccn_opt.py            (writes results/wccn_opt.md and results/raw/wccn_opt.json)
"""
import json, os, sys
import numpy as np
from sklearn.covariance import ledoit_wolf_shrinkage, oas
from src.evaluate import evaluate
from src.extract import load_cfg
from src.methods import CoupledDiscriminant, WCCN, fit_cv, l2n, _scatter, _top_generalised
from run_scface import ALPHAS

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
cfg = load_cfg("configs/paths.yaml")
d = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
X0, subj, dom, dist = d["feats"].astype(np.float64), d["subject"], d["domain"], d["dist"]
H, L = dom == "H", dom == "L"
subjects = np.unique(subj)
C = "confident_false_match@far=0.01"


def residuals(kind, Xh, yh, Xl, yl):
    """within-class residuals exactly as each method builds S_w"""
    if kind == "wccn":
        X = l2n(np.vstack([Xh, Xl])); y = np.concatenate([yh, yl]); Z = X - X.mean(0)
        cs = np.unique(y); M = np.stack([Z[y == c].mean(0) for c in cs]); return Z - M[np.searchsorted(cs, y)]
    Xh, Xl = l2n(Xh), l2n(Xl); Zh, Zl = Xh - Xh.mean(0), Xl - Xl.mean(0)
    cs = np.unique(yh); M = np.stack([Zh[yh == c].mean(0) for c in cs]); return Zl - M[np.searchsorted(cs, yl)]


def alpha_from(est, D):
    # the paper's S = (1-a)(p/trSw)Sw + a I is (p/trSw) x [(1-a)Sw + a (trSw/p) I]:
    # a equals the shrinkage intensity toward the scaled identity, as LW/OAS estimate it
    if est == "lw":
        return float(ledoit_wolf_shrinkage(D, assume_centered=True))
    return float(oas(D, assume_centered=True)[1])


class Pre:
    """feature pre-map (power / PCA / LDA) fitted on training data, then a method"""
    def __init__(self, f, m): self.f, self.m = f, m
    def transform_h(self, X): return self.m.transform_h(self.f(X))
    def transform_l(self, X): return self.m.transform_l(self.f(X))


def make(kind, a):
    return WCCN(alpha=a) if kind == "wccn" else CoupledDiscriminant(alpha=a)


rows = {}
def add(name, r): rows.setdefault(name, []).append({"rank1": r["rank1"], "eer": r["eer"], "cfm": r[C], "tar": r["tar@far=0.01"]})

for seed in range(5):
    rng = np.random.default_rng(seed)
    train = set(rng.choice(subjects, 50, replace=False).tolist())
    tr = np.array([s in train for s in subj])
    g, p = ~tr & H, ~tr & L & (dist == 1)
    for feat_name, X in (("", X0), (" + power", np.sign(X0) * np.sqrt(np.abs(X0)))):
        Xh, yh, Xl, yl = X[tr & H], subj[tr & H], X[tr & L], subj[tr & L]
        for kind, lab in (("wccn", "WCCN"), ("prop", "Proposed")):
            m, a = fit_cv(lambda x: make(kind, x), ALPHAS, Xh, yh, Xl, yl, seed=seed)
            add(f"{lab}{feat_name}, alpha by CV", evaluate(m.transform_h(X[g]), subj[g], m.transform_l(X[p]), subj[p]))
            rows.setdefault(f"_alpha {lab}{feat_name} CV", []).append(a)
            D = residuals(kind, Xh, yh, Xl, yl)
            for est, en in (("lw", "Ledoit-Wolf"), ("oas", "OAS")):
                a2 = alpha_from(est, D)
                m2 = make(kind, a2).fit(Xh, yh, Xl, yl)
                add(f"{lab}{feat_name}, alpha by {en}", evaluate(m2.transform_h(X[g]), subj[g], m2.transform_l(X[p]), subj[p]))
                rows.setdefault(f"_alpha {lab}{feat_name} {en}", []).append(a2)
        if feat_name == "":
            r = evaluate(l2n(X[g]), subj[g], l2n(X[p]), subj[p]); add("Raw features", r)
    # dimension reduction before the method (training features of both domains only)
    Xh, yh, Xl, yl = X0[tr & H], subj[tr & H], X0[tr & L], subj[tr & L]
    Ztr = np.vstack([l2n(Xh), l2n(Xl)]); mu = Ztr.mean(0)
    U, s_, Vt = np.linalg.svd(Ztr - mu, full_matrices=False)
    for k in (64, 128, 256):
        P = Vt[:k].T; f = (lambda P_: lambda Xa: (l2n(Xa) - mu) @ P_)(P)
        for kind, lab in (("wccn", "WCCN"), ("prop", "Proposed")):
            m, _ = fit_cv(lambda x: make(kind, x), ALPHAS, f(Xh), yh, f(Xl), yl, seed=seed)
            mm = Pre(f, m); add(f"PCA-{k} -> {lab}", evaluate(mm.transform_h(X0[g]), subj[g], mm.transform_l(X0[p]), subj[p]))
    y = np.concatenate([yh, yl]); Zp = (Ztr - mu) @ Vt[:200].T
    Sw, Sb = _scatter(Zp, y); Sw += 1e-3 * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    Wl = Vt[:200].T @ _top_generalised(Sb, Sw, len(np.unique(y)) - 1)
    f = lambda Xa: (l2n(Xa) - mu) @ Wl
    for kind, lab in (("wccn", "WCCN"), ("prop", "Proposed")):
        m, _ = fit_cv(lambda x: make(kind, x), ALPHAS, f(Xh), yh, f(Xl), yl, seed=seed)
        mm = Pre(f, m); add(f"LDA (49 dims) -> {lab}", evaluate(mm.transform_h(X0[g]), subj[g], mm.transform_l(X0[p]), subj[p]))
    print("split", seed, "done", flush=True)

json.dump(rows, open(os.path.join(OUT, "raw", "wccn_opt.json"), "w"), indent=1)
from scipy.stats import t as T
ci = lambda v: f"{100*np.mean(v):.1f} ± {100*T.ppf(.975, len(v)-1)*np.std(v, ddof=1)/np.sqrt(len(v)):.1f}"
lines = ["| Variant (SCface 4.20 m) | Rank-1 | EER | CFM | TAR@1% | alpha per split |", "|---|---|---|---|---|---|"]
for k, v in rows.items():
    if k.startswith("_"): continue
    key = "_alpha " + k.replace(", alpha by CV", " CV").replace(", alpha by Ledoit-Wolf", " Ledoit-Wolf").replace(", alpha by OAS", " OAS")
    al = ", ".join(f"{a:.2f}" for a in rows[key]) if key in rows else ""
    lines.append(f"| {k} | {ci([r['rank1'] for r in v])} | {ci([r['eer'] for r in v])} | {ci([r['cfm'] for r in v])} | {ci([r['tar'] for r in v])} | {al} |")
md = "\n".join(lines); open(os.path.join(OUT, "wccn_opt.md"), "w").write(md + "\n"); print(md)
