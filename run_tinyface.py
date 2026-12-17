"""TinyFace 1:N identification (official protocol): 3,728 probes searched in
4,443 mated gallery images + 153,428 distractors (157,871 in total).

The projections are fitted on the TinyFace training set (2,570 identities):
for every training identity with two or more images, the first image (sorted
file name) plays the gallery role and the others the probe role. Methods: raw
features, domain centring, proposed (alpha by inner CV on training identities).
Both extractors. Rank-k = a mated gallery image of the probe's identity among
the k best of all 157,871 (GPU). Optional: restored probes (work/tinyface_restored_*.npz)
with raw buffalo_l features against the same gallery.
Output: results/tinyface.md
"""
import argparse
import glob
import os

import numpy as np
import torch

from src.extract import load_cfg
from src.methods import Raw, CoupledDiscriminant, fit_cv

ALPHAS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
dev = torch.device("cuda")


def ranks(G, gid, P, pid, ks=(1, 5, 10, 20)):
    Gt = torch.as_tensor(G, device=dev).half()
    out = {k: 0 for k in ks}
    for i in range(0, len(P), 512):
        S = torch.as_tensor(P[i:i + 512], device=dev).half() @ Gt.T
        top = S.topk(max(ks), dim=1).indices.cpu().numpy()
        hit = gid[top] == pid[i:i + 512, None]
        for k in ks:
            out[k] += int(hit[:, :k].any(1).sum())
    return {k: v / len(P) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d = np.load(os.path.join(cfg["work_dir"], "tinyface_feats.npz"))
    subj, kind, det = d["subject"], d["kind"], d["detected"]
    TR, P, G = kind == "train", kind == "probe", (kind == "gallery") | (kind == "distractor")
    # training: first image of each identity -> gallery role, the rest -> probe role
    idx = np.where(TR)[0]
    first = {}
    for i in idx:
        first.setdefault(subj[i], i)
    multi = {s for s in first if (subj[idx] == s).sum() >= 2}
    th = np.array([i for s, i in first.items() if s in multi])
    tl = np.array([i for i in idx if subj[i] in multi and first[subj[i]] != i])
    print(f"train identities {len(multi)}, gallery-role {len(th)}, probe-role {len(tl)}; "
          f"detected: train {det[TR].mean():.3f} probe {det[P].mean():.3f} gallery {det[G].mean():.3f}", flush=True)
    lines = [f"Gallery {G.sum():,} images ({(kind == 'gallery').sum():,} mated + {(kind == 'distractor').sum():,} distractors), "
             f"{P.sum():,} probes; face detected in {100 * det[P].mean():.1f}% of probes, {100 * det[G].mean():.1f}% of gallery.", "",
             "| Extractor | Method | Rank-1 | Rank-5 | Rank-10 | Rank-20 |", "|---|---|---|---|---|---|"]
    for model in ("buffalo", "adaface"):
        X = d[f"feats_{model}"]
        ours, al = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, X[th], subj[th], X[tl], subj[tl], seed=0)
        cent = CoupledDiscriminant(alpha=1.0).fit(X[th], subj[th], X[tl], subj[tl])
        for name, m in (("Raw features", Raw()), ("Domain centring only", cent), (f"Proposed (alpha = {al:g})", ours)):
            r = ranks(m.transform_h(X[G]), subj[G], m.transform_l(X[P]), subj[P])
            lines.append(f"| {model} | {name} | " + " | ".join(f"{100 * r[k]:.2f}" for k in (1, 5, 10, 20)) + " |")
            print(lines[-1], flush=True)
    for f in sorted(glob.glob(os.path.join(cfg["work_dir"], "tinyface_restored_*.npz"))):
        tag = os.path.basename(f)[len("tinyface_restored_"):-4]
        rr = np.load(f)
        assert (rr["probe_index"] == np.where(P)[0]).all()
        r = ranks(d["feats_buffalo"][G], subj[G], rr["feats"], subj[P])
        lines.append(f"| buffalo | Restored probes: {tag} | " + " | ".join(f"{100 * r[k]:.2f}" for k in (1, 5, 10, 20)) + " |")
        print(lines[-1], flush=True)
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    open("results/tinyface.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
