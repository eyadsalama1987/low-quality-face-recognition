"""Restore every XQLFW protocol image with GFP-GAN / CodeFormer and embed it,
to check the claim that restoration helps on XQLFW (Bengherabi et al., 2023)
with our extractor and protocol.

XQLFW images are already aligned to the ArcFace 112x112 5-point template, so
each image is mapped to the 512x512 FFHQ template with the fixed similarity
transform between the two templates, restored (aligned mode), mapped back,
and embedded -- the same pipeline as src/restore.py. --method none is the
same-pipeline control.

    python -m src.restore_xqlfw --method gfpgan
Output: work/xqlfw_restored_<tag>.npz  (feats, paths in the order of xqlfw_feats.npz)
"""
import argparse
import os

import cv2
import numpy as np

from . import datasets
from .extract import load_cfg, build_app, embed_aligned
from .restore import _FFHQ5, add_args, make_restorer

ARCFACE5 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tag, restore = make_restorer(a)
    app = build_app(cfg["insightface_root"])
    up, _ = cv2.estimateAffinePartial2D(ARCFACE5, _FFHQ5, method=cv2.LMEDS)
    down = cv2.invertAffineTransform(up)

    paths = np.load(os.path.join(cfg["work_dir"], "xqlfw_feats.npz"))["paths"]
    img_dir = datasets._first_dir(cfg["xqlfw_root"], ["xqlfw_aligned_112"])
    feats = []
    for i, p in enumerate(paths):
        name = os.path.basename(str(p))
        person = name.rsplit("_", 1)[0]
        img = cv2.imread(os.path.join(img_dir, person, name))
        f512 = cv2.warpAffine(img, up, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        r112 = cv2.warpAffine(restore(f512), down, (112, 112), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_REPLICATE)
        feats.append(embed_aligned(app, r112))
        if i % 1000 == 0:
            print(f"{tag}: {i}/{len(paths)}", flush=True)
    if tag == "dump":
        print("dumped", restore.i, "faces to", a.dir); return
    out = os.path.join(cfg["work_dir"], f"xqlfw_restored_{tag}.npz")
    np.savez(out, feats=np.stack(feats), paths=paths)
    print("saved", out)


if __name__ == "__main__":
    main()
