"""Features for FRMDB and TinyFace with BOTH extractors (buffalo_l, AdaFace
IR-101) from the same aligned 112x112 faces.

Alignment: the InsightFace detector is run on the image enlarged (long side to
>= 224 px) and padded, its 5 landmarks are mapped back to the original image
and the face is warped to the ArcFace template from the ORIGINAL pixels
(insightface norm_crop). If no face is found the whole crop is resized to
112x112 and flagged (detected = False).

FRMDB (Contardo et al., Sensors 2023), cropped release:
  gallery = frontal mugshot Img_33 (0 deg horizontal, 0 deg vertical) per subject,
  probes  = surveillance face crops Img_01..Img_05 (subjects 001-039: five
            352x288 cameras; 040-067: three HD cameras).
TinyFace (Cheng et al., ACCV 2018): Training_Set, Probe, Gallery_Match,
  Gallery_Distractor (identity = file-name prefix; distractors = -1).

    python -m src.embed_extra --dataset frmdb    --root <FRMDB repo dir>
    python -m src.embed_extra --dataset tinyface --root <tinyface dir>
Output: <work_dir>/<dataset>_feats.npz
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch

from .extract import load_cfg, build_app
from .extract_adaface import load_adaface, embed as embed_adaface


def detect_kps(app, img, min_side=224, pad=0.5):
    h, w = img.shape[:2]
    s = max(1.0, min_side / max(h, w))
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else img
    ph, pw = int(big.shape[0] * pad), int(big.shape[1] * pad)
    canvas = cv2.copyMakeBorder(big, ph, ph, pw, pw, cv2.BORDER_REPLICATE)
    faces = app.get(canvas)
    if not faces:
        return None
    c = np.array([canvas.shape[1] / 2, canvas.shape[0] / 2])
    f = max(faces, key=lambda f: f.det_score - 1e-3 * np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - c))
    return (f.kps - np.array([pw, ph])) / s


def align_all(app, paths, log_every=5000):
    from insightface.utils import face_align
    faces, det, kps_all = [], [], []
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        k = detect_kps(app, img)
        if k is None:
            faces.append(cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)); det.append(False)
            kps_all.append(np.full((5, 2), np.nan, np.float32))
        else:
            faces.append(face_align.norm_crop(img, k.astype(np.float32), image_size=112)); det.append(True)
            kps_all.append(k.astype(np.float32))
        if i % log_every == 0:
            print(f"  aligned {i}/{len(paths)}", flush=True)
    return faces, np.array(det), np.stack(kps_all)


def embed_buffalo(app, faces, bs=256):
    rec = app.models["recognition"]
    out = []
    for i in range(0, len(faces), bs):
        f = rec.get_feat(faces[i:i + bs])
        out.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    return np.concatenate(out).astype(np.float32)


def frmdb_items(root):
    base = os.path.join(root, "frmdb", "cropped")
    items = []
    for sd in sorted(os.listdir(os.path.join(base, "mugshots"))):
        g = os.path.join(base, "mugshots", sd, "Img_33.png")
        if os.path.exists(g):
            items.append((g, int(sd), "gallery", 0))
        for p in sorted(glob.glob(os.path.join(base, "surveillance", sd, "Img_0*.png"))):
            items.append((p, int(sd), "probe", int(os.path.basename(p)[4:6])))
    return items


def tinyface_items(root):
    items = []
    for p in sorted(glob.glob(os.path.join(root, "Training_Set", "*", "*.jpg"))):
        items.append((p, int(os.path.basename(os.path.dirname(p))), "train", 0))
    for part, kind in (("Probe", "probe"), ("Gallery_Match", "gallery")):
        for p in sorted(glob.glob(os.path.join(root, "Testing_Set", part, "*.jpg"))):
            items.append((p, int(os.path.basename(p).split("_")[0]), kind, 0))
    for p in sorted(glob.glob(os.path.join(root, "Testing_Set", "Gallery_Distractor", "*.jpg"))):
        items.append((p, -1, "distractor", 0))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["frmdb", "tinyface"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--adaface_dir", default="/workspace/lqfr_research/models_ext/adaface_ir101_webface12m")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    app = build_app(cfg["insightface_root"])
    items = frmdb_items(a.root) if a.dataset == "frmdb" else tinyface_items(a.root)
    paths = [i[0] for i in items]
    print(a.dataset, len(items), "images", flush=True)
    faces, det, kps = align_all(app, paths)
    fb = embed_buffalo(app, faces)
    net = load_adaface(a.adaface_dir, torch.device("cuda"))
    fa, na = embed_adaface(net, faces, torch.device("cuda"))
    out = os.path.join(cfg["work_dir"], f"{a.dataset}_feats.npz")
    np.savez(out, feats_buffalo=fb, feats_adaface=fa, norm_adaface=na, detected=det, kps=kps,
             subject=np.array([i[1] for i in items]), kind=np.array([i[2] for i in items]),
             cam=np.array([i[3] for i in items]), paths=np.array(paths))
    for k in np.unique([i[2] for i in items]):
        m = np.array([i[2] for i in items]) == k
        print(f"{k}: {m.sum()} images, detected {det[m].mean():.3f}", flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
