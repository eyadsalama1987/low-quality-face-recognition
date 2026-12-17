"""Restore the 3,728 TinyFace probes with GFP-GAN / CodeFormer (or the identity,
"none" = same-pipeline control) and embed them with buffalo_l, as in
src/restore.py: the probe is warped from its 5 detected landmarks to the
512x512 FFHQ template, restored, mapped to the ArcFace 112x112 template and
embedded. Probes without a detected face keep their unrestored feature.

    python -m src.restore_tinyface --method gfpgan
Output: <work_dir>/tinyface_restored_<tag>.npz (feats, probe_index)
"""
import argparse
import os

import cv2
import numpy as np

from .extract import load_cfg, build_app, embed_aligned
from .restore import _FFHQ5, add_args, make_restorer
from .restore_xqlfw import ARCFACE5


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tag, restore = make_restorer(a)
    app = build_app(cfg["insightface_root"])
    d = np.load(os.path.join(cfg["work_dir"], "tinyface_feats.npz"))
    pidx = np.where(d["kind"] == "probe")[0]
    # read every array ONCE (indexing the npz inside the loop re-reads the whole array each time)
    KPS, DET, FB, PATHS = d["kps"][pidx], d["detected"][pidx], d["feats_buffalo"][pidx], d["paths"][pidx]
    down, _ = cv2.estimateAffinePartial2D(_FFHQ5, ARCFACE5, method=cv2.LMEDS)
    feats = []
    for n in range(len(pidx)):
        k = KPS[n]
        if not DET[n] or np.isnan(k).any():
            feats.append(FB[n]); continue
        img = cv2.imread(str(PATHS[n]))
        M, _ = cv2.estimateAffinePartial2D(k.astype(np.float32), _FFHQ5, method=cv2.LMEDS)
        f512 = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        r112 = cv2.warpAffine(restore(f512), down, (112, 112), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        feats.append(embed_aligned(app, r112))
        if n % 1000 == 0:
            print(f"{tag}: {n}/{len(pidx)}", flush=True)
    if tag == "dump":
        print("dumped", restore.i, "faces to", a.dir); return
    np.savez(os.path.join(cfg["work_dir"], f"tinyface_restored_{tag}.npz"), feats=np.stack(feats), probe_index=pidx)
    print("saved", tag)


if __name__ == "__main__":
    main()
