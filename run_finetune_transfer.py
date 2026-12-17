"""Does a network fine-tuned on SCface keep its accuracy elsewhere?

AdaFace IR-101 is fine-tuned on ALL 130 SCface subjects (mugshots + surveillance
images, the same recipe and fixed budget as run_finetune.py; three seeds) and
applied unchanged to XQLFW (official ten folds) and FRMDB (same ten splits as
run_frmdb.py, test subjects, all cameras). References on the same data: AdaFace
raw features, and AdaFace + the proposed projections fitted on all of SCface.
Output: results/finetune_transfer.md
"""
import argparse
import os

import cv2
import numpy as np
import torch

from src import datasets
from src.evaluate import evaluate
from src.extract import load_cfg, align_by_landmarks, build_app
from src.embed_extra import detect_kps, frmdb_items
from src.methods import CoupledDiscriminant, fit_cv
from run_finetune import finetune, features, to_tensor
from run_scface import ALPHAS
from run_xqlfw import read_scores, fold_accuracy
from sklearn.metrics import roc_curve


def xqlfw_eval(F, lo, hi, y):
    s = np.sum(F[lo] * F[hi], axis=1)
    acc = fold_accuracy(s, y)
    fpr, tpr, _ = roc_curve(y, s)
    return acc.mean(), tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--model_dir", default="/workspace/lqfr_research/models_ext/adaface_ir101_webface12m")
    ap.add_argument("--adaface_work", default="/workspace/lqfr_research/work_adaface")
    ap.add_argument("--frmdb_root", default="/workspace/lqfr_research/datasets/FRMDB/repo")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    from insightface.utils import face_align

    # SCface training data (all 130 subjects)
    S = datasets.scface(cfg["scface_root"])
    XT = to_tensor([align_by_landmarks(cv2.imread(s["path"]), s["lmk"]) for s in S])
    ys = np.array([s["subject"] for s in S])
    sc = np.load(os.path.join(a.adaface_work, "scface_feats.npz"))
    SX, Sd = sc["feats"], sc["domain"]
    proj, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, SX[Sd == "H"], ys[Sd == "H"], SX[Sd == "L"], ys[Sd == "L"], seed=0)

    # XQLFW pairs (low-quality image = probe side)
    xq = np.load(os.path.join(a.adaface_work, "xqlfw_feats.npz"))
    paths = xq["paths"]
    row = {os.path.basename(str(p)): i for i, p in enumerate(paths)}
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    q = read_scores(datasets._first(cfg["xqlfw_root"], ["xqlfw_scores.txt"]))
    lo, hi, y = [], [], []
    for pa, pb, same in pairs:
        na, nb = os.path.basename(pa), os.path.basename(pb)
        l, h = (na, nb) if q[na] <= q[nb] else (nb, na)
        lo.append(row[l]); hi.append(row[h]); y.append(same)
    lo, hi, y = map(np.array, (lo, hi, y))
    img_dir = datasets._first_dir(cfg["xqlfw_root"], ["xqlfw_aligned_112"])
    XQ = to_tensor([cv2.imread(os.path.join(img_dir, os.path.basename(str(p)).rsplit("_", 1)[0], os.path.basename(str(p))))
                    for p in paths])

    # FRMDB faces (same alignment as src/embed_extra.py)
    app = build_app(cfg["insightface_root"])
    items = frmdb_items(a.frmdb_root)
    fr_faces = []
    for p, _, _, _ in items:
        img = cv2.imread(p); k = detect_kps(app, img)
        fr_faces.append(face_align.norm_crop(img, k.astype(np.float32), 112) if k is not None
                        else cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC))
    FT = to_tensor(fr_faces)
    fsubj = np.array([i[1] for i in items]); fkind = np.array([i[2] for i in items])
    fd = np.load(os.path.join(cfg["work_dir"], "frmdb_feats.npz"))
    assert (fd["subject"] == fsubj).all()
    FA = fd["feats_adaface"]
    FH, FL = fkind == "gallery", fkind == "probe"
    fsubjects = np.unique(fsubj[FH])

    def frmdb_eval(G_fn, P_fn):
        r1 = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            train = set(rng.choice(fsubjects, 27, replace=False).tolist())
            te = np.array([s not in train for s in fsubj])
            r = evaluate(G_fn(te & FH), fsubj[te & FH], P_fn(te & FL), fsubj[te & FL]); r1.append(r["rank1"])
        return np.mean(r1)

    lines = ["| Model | XQLFW accuracy | XQLFW TAR@FAR=1% | FRMDB rank-1 (all cameras, test subjects) |", "|---|---|---|---|"]
    XA = xq["feats"]
    acc, tar = xqlfw_eval(XA, lo, hi, y)
    lines.append(f"| AdaFace, raw features | {100 * acc:.2f} | {100 * tar:.2f} | {100 * frmdb_eval(lambda m: FA[m], lambda m: FA[m]):.1f} |")
    PX = np.zeros_like(XA); PX[hi] = proj.transform_h(XA[hi]); PX[lo] = proj.transform_l(XA[lo])
    s = np.sum(proj.transform_h(XA[hi]) * proj.transform_l(XA[lo]), axis=1)
    accp = fold_accuracy(s, y).mean(); fpr, tpr, _ = roc_curve(y, s); tarp = tpr[max(np.searchsorted(fpr, 0.01, side="right") - 1, 0)]
    lines.append(f"| AdaFace + proposed (fitted on SCface) | {100 * accp:.2f} | {100 * tarp:.2f} | "
                 f"{100 * frmdb_eval(lambda m: proj.transform_h(FA[m]), lambda m: proj.transform_l(FA[m])):.1f} |")
    for seed in range(3):
        net, _ = finetune(a.model_dir, XT, ys, seed=seed)
        FQ, FF = features(net, XQ), features(net, FT)
        acc, tar = xqlfw_eval(FQ, lo, hi, y)
        lines.append(f"| AdaFace fine-tuned on SCface (seed {seed}) | {100 * acc:.2f} | {100 * tar:.2f} | "
                     f"{100 * frmdb_eval(lambda m: FF[m], lambda m: FF[m]):.1f} |")
        print(lines[-1], flush=True)
        del net; torch.cuda.empty_cache()
    md = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    open("results/finetune_transfer.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
