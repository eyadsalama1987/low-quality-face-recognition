"""Synthetic low-quality probes made from the clear gallery photographs.

Each SCface mugshot is aligned to the ArcFace 112x112 template (it is high
resolution, so this crop is clean), then degraded K times the way a distant
street camera or phone photo degrades a face, and embedded with the same
extractor:
  1. down-scale so that the inter-ocular distance becomes t pixels
     (t ~ U[t_min, t_max]; ArcFace template has 35.2 px), INTER_AREA;
  2. Gaussian blur (sigma ~ U[0, 1.2] at the low resolution);
  3. brightness / contrast / gamma jitter, grey-scale with p = 0.2;
  4. Gaussian sensor noise (sigma ~ U[0, 8] grey levels);
  5. JPEG compression (quality ~ U[30, 90]);
  6. up-scale back to 112x112 (bicubic), as the real probes are.
No surveillance image is used. Output: work/scface_synth.npz
    feats (N,512), subject (N,), iod (N,)

    python -m src.synth --config configs/paths.yaml --k 20
"""
import argparse
import os

import cv2
import numpy as np

from . import datasets
from .extract import load_cfg, build_app, embed_aligned, align_by_landmarks

TEMPLATE_IOD = 73.5318 - 38.2946


def degrade(face112, t, rng):
    s = t / TEMPLATE_IOD
    n = max(int(round(112 * s)), 8)
    img = cv2.resize(face112, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    sig = rng.uniform(0, 1.2)
    if sig > 0.1:
        img = cv2.GaussianBlur(img, (0, 0), sig)
    img = img * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.2:
        g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32)
    img = img + rng.normal(0, rng.uniform(0, 8), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(30, 90))])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--k", type=int, default=20, help="degraded copies per photograph")
    ap.add_argument("--t-min", type=float, default=7.0)
    ap.add_argument("--t-max", type=float, default=35.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    app = build_app(cfg["insightface_root"])
    rng = np.random.default_rng(a.seed)
    mugs = [s for s in datasets.scface(cfg["scface_root"]) if s["domain"] == "H"]
    feats, subj, iod = [], [], []
    for i, s in enumerate(mugs):
        face = align_by_landmarks(cv2.imread(s["path"]), s["lmk"])
        for _ in range(a.k):
            t = rng.uniform(a.t_min, a.t_max)
            feats.append(embed_aligned(app, degrade(face, t, rng)))
            subj.append(s["subject"])
            iod.append(t)
        if i % 20 == 0:
            print(f"{i}/{len(mugs)}", flush=True)
    out = os.path.join(cfg["work_dir"], "scface_synth.npz")
    np.savez(out, feats=np.stack(feats), subject=np.array(subj), iod=np.array(iod))
    print("saved", out, len(feats))


if __name__ == "__main__":
    main()
