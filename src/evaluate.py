"""Identification and verification metrics.

Gallery: one H feature per identity. Probes: L features.
All features are expected to be L2-normalised (cosine = dot product).
"""
import numpy as np
from sklearn.metrics import roc_curve, auc


def identification(G, g_ids, P, p_ids, ranks=(1, 5, 10)):
    S = P @ G.T
    order = np.argsort(-S, axis=1)
    hits = g_ids[order] == p_ids[:, None]
    first = np.where(hits.any(1), hits.argmax(1), len(g_ids))
    out = {f"rank{r}": float((first < r).mean()) for r in ranks}
    top1 = order[:, 0]
    out["_top1_score"] = S[np.arange(len(P)), top1]
    out["_top1_correct"] = g_ids[top1] == p_ids
    return out


def verification(G, g_ids, P, p_ids, fars=(1e-2, 1e-3)):
    """All probe x gallery pairs: genuine = same identity."""
    S = (P @ G.T).ravel()
    lab = (p_ids[:, None] == g_ids[None, :]).ravel().astype(int)
    fpr, tpr, thr = roc_curve(lab, S)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    out = {"eer": float((fpr[i] + fnr[i]) / 2), "auc": float(auc(fpr, tpr))}
    # Operating points at a given FAR are read from the FULL ROC (every distinct score is a
    # threshold), so the threshold is the lowest score whose false accept rate (share of
    # impostor pairs scoring >= it) does not exceed `far`. The default ROC used above for EER
    # and AUC drops collinear points, which would place the threshold at a FAR below `far`.
    fpr_f, tpr_f, thr_f = roc_curve(lab, S, drop_intermediate=False)
    for far in fars:
        j = np.searchsorted(fpr_f, far, side="right") - 1
        out[f"tar@far={far:g}"] = float(tpr_f[max(j, 0)])
        out[f"_thr@far={far:g}"] = float(thr_f[max(j, 0)])
    out["_roc"] = (fpr, tpr)
    return out


def false_match_rate(ident, thr):
    """Share of probes whose top-1 is a WRONG person yet scores above the
    verification threshold -- i.e. a confident wrong answer, the failure
    mode generative restoration is suspected of causing."""
    wrong = ~ident["_top1_correct"]
    return float((wrong & (ident["_top1_score"] >= thr)).mean())


def evaluate(G, g_ids, P, p_ids):
    idn = identification(G, g_ids, P, p_ids)
    ver = verification(G, g_ids, P, p_ids)
    res = {k: v for k, v in {**idn, **ver}.items() if not k.startswith("_")}
    res["confident_false_match@far=0.01"] = false_match_rate(idn, ver["_thr@far=0.01"])
    res["_roc"] = ver["_roc"]
    return res
