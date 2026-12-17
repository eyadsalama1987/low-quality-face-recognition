"""Extract 512-d InsightFace (buffalo_l) embeddings once and cache them.

    python -m src.extract --dataset scface
    python -m src.extract --dataset xqlfw

Output (work_dir, never committed):
    scface_feats.npz : feats, subject, domain, cam, dist, detected
    xqlfw_feats.npz  : feats, paths  (+ pairs are re-read from the dataset)

Surveillance frames can be too small for the detector; when no face is found
the whole crop is resized to 112x112 and embedded, and detected=False is
recorded so the paper can report the detection rate per distance honestly.
"""
import argparse
import os

import cv2
import numpy as np
import yaml

from . import datasets


def load_cfg(path="configs/paths.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["insightface_root"] = os.path.expanduser(cfg["insightface_root"])
    os.makedirs(cfg["work_dir"], exist_ok=True)
    return cfg


def build_app(root, det_thresh=0.1, det_size=640):
    import onnxruntime as ort
    try:  # load the CUDA/cuDNN libraries shipped with torch's pip packages
        ort.preload_dlls()
    except Exception:
        pass
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=root,
                       allowed_modules=["detection", "recognition"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_thresh=det_thresh, det_size=(det_size, det_size))
    return app


def embed_face(app, img):
    """Largest detected face -> (embedding, True); else whole image -> (emb, False)."""
    faces = app.get(img)
    if faces:
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return f.normed_embedding.astype(np.float32), True
    return embed_aligned(app, cv2.resize(img, (112, 112))), False


# ArcFace 112x112 template: left eye, right eye, nose, mouth centre
# (mouth centre = mean of the template's two mouth corners).
_TEMPLATE4 = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                       [56.0252, 71.7366], [56.1396, 92.2848]], dtype=np.float32)


def align_by_landmarks(img, lmk4):
    """Similarity transform from the dataset's 4 annotated points to the
    ArcFace template -> 112x112 aligned crop (no detector involved)."""
    M, _ = cv2.estimateAffinePartial2D(lmk4.astype(np.float32), _TEMPLATE4, method=cv2.LMEDS)
    return cv2.warpAffine(img, M, (112, 112), borderMode=cv2.BORDER_REPLICATE)


def embed_aligned(app, img112):
    rec = app.models["recognition"]
    e = rec.get_feat(img112).ravel()
    return (e / np.linalg.norm(e)).astype(np.float32)


def run_scface(cfg, app):
    samples = datasets.scface(cfg["scface_root"])
    if not samples:
        raise SystemExit("no SCface files matched -- check scface_root / file names")
    # Main protocol: align with the dataset's manual landmarks (standard for
    # SCface, and independent of detector failures on tiny faces).
    # The detector path is kept as a secondary, fully automatic setting.
    feats, feats_det, det = [], [], []
    for i, s in enumerate(samples):
        img = cv2.imread(s["path"])
        feats.append(embed_aligned(app, align_by_landmarks(img, s["lmk"])))
        e, ok = embed_face(app, img)
        feats_det.append(e)
        det.append(ok)
        if i % 200 == 0:
            print(f"{i}/{len(samples)}")
    out = os.path.join(cfg["work_dir"], "scface_feats.npz")
    np.savez(out, feats=np.stack(feats), feats_detector=np.stack(feats_det),
             detected=np.array(det),
             subject=np.array([s["subject"] for s in samples]),
             domain=np.array([s["domain"] for s in samples]),
             cam=np.array([s["cam"] or 0 for s in samples]),
             dist=np.array([s["dist"] or 0 for s in samples]))
    print("saved", out, "| detection rate:", float(np.mean(det)))


def run_xqlfw(cfg, app):
    pairs = datasets.xqlfw_pairs(cfg["xqlfw_root"])
    paths = sorted({p for a, b, _ in pairs for p in (a, b)})
    feats = [embed_aligned(app, cv2.imread(p)) for p in paths]
    out = os.path.join(cfg["work_dir"], "xqlfw_feats.npz")
    np.savez(out, feats=np.stack(feats), paths=np.array(paths))
    print("saved", out, "|", len(paths), "images,", len(pairs), "pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["scface", "xqlfw"], required=True)
    ap.add_argument("--config", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    app = build_app(cfg["insightface_root"])
    {"scface": run_scface, "xqlfw": run_xqlfw}[a.dataset](cfg, app)
