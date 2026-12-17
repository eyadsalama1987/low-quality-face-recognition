"""Extract AdaFace IR-101 (WebFace12M) features for SCface and XQLFW with the
SAME aligned 112x112 faces as the buffalo_l features (src/extract.py), so that
only the recognition model differs.

Weights: Hugging Face minchul/cvlface_adaface_ir101_webface12m (model.safetensors),
network code models/iresnet/model.py of the same repository (pure PyTorch; its
fvcore import is only for FLOP counting and is stubbed). Input: RGB, scaled to
[-1, 1]. Output: 512-d feature; its norm is kept (AdaFace's quality proxy).

    python -m src.extract_adaface --model_dir <repo dir> --out_dir <work dir>
Writes <out_dir>/scface_feats.npz (feats = landmark alignment, feats_detector =
detector alignment, plus norms) and <out_dir>/xqlfw_feats.npz.
"""
import argparse
import os
import sys
import types

import cv2
import numpy as np
import torch

from . import datasets
from .extract import load_cfg, build_app, align_by_landmarks


def load_adaface(model_dir, device):
    sys.modules.setdefault("fvcore", types.ModuleType("fvcore"))
    nn_stub = types.ModuleType("fvcore.nn")
    nn_stub.flop_count = lambda *a, **k: None
    sys.modules.setdefault("fvcore.nn", nn_stub)
    sys.path.insert(0, os.path.join(model_dir, "models", "iresnet"))
    from model import IR_101                      # noqa: E402  (repository network code)
    from safetensors.torch import load_file
    net = IR_101([112, 112], output_dim=512)
    sd = {k[len("model.net."):]: v for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items()
          if k.startswith("model.net.")}
    missing, unexpected = net.load_state_dict(sd, strict=True), None
    return net.eval().to(device)


@torch.no_grad()
def embed(net, faces_bgr, device, bs=128):
    out, norms = [], []
    for i in range(0, len(faces_bgr), bs):
        b = np.stack([f[:, :, ::-1] for f in faces_bgr[i:i + bs]]).astype(np.float32) / 255.0   # BGR -> RGB
        x = torch.from_numpy((b - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous().to(device)
        f = net(x).float()
        n = f.norm(dim=1, keepdim=True)
        out.append((f / n).cpu().numpy()); norms.append(n.squeeze(1).cpu().numpy())
    return np.concatenate(out), np.concatenate(norms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda")
    net = load_adaface(a.model_dir, dev)
    app = build_app(cfg["insightface_root"])
    from insightface.utils import face_align

    # SCface: same samples and order as src/extract.py
    S = datasets.scface(cfg["scface_root"])
    lm, det, detected = [], [], []
    for s in S:
        img = cv2.imread(s["path"])
        lm.append(align_by_landmarks(img, s["lmk"]))
        faces = app.get(img)
        if faces:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            det.append(face_align.norm_crop(img, f.kps, image_size=112)); detected.append(True)
        else:
            det.append(cv2.resize(img, (112, 112))); detected.append(False)
    F, N = embed(net, lm, dev)
    FD, ND = embed(net, det, dev)
    ref = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))
    assert len(ref["subject"]) == len(S) and (ref["subject"] == np.array([s["subject"] for s in S])).all()
    np.savez(os.path.join(a.out_dir, "scface_feats.npz"), feats=F, feats_detector=FD, norm=N, norm_detector=ND,
             detected=np.array(detected), subject=ref["subject"], domain=ref["domain"], cam=ref["cam"], dist=ref["dist"])
    print("scface", F.shape, "detected", int(np.sum(detected)), flush=True)

    # XQLFW: same image list and order as the buffalo_l features
    paths = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))["paths"]
    img_dir = datasets._first_dir(cfg["xqlfw_root"], ["xqlfw_aligned_112"])
    faces = []
    for p in paths:
        name = os.path.basename(str(p))
        faces.append(cv2.imread(os.path.join(img_dir, name.rsplit("_", 1)[0], name)))
    XF, XN = embed(net, faces, dev)
    np.savez(os.path.join(a.out_dir, "xqlfw_feats.npz"), feats=XF, norm=XN, paths=paths)
    print("xqlfw", XF.shape, flush=True)


if __name__ == "__main__":
    main()
