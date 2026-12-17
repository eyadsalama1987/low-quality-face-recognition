"""Generative restoration baseline: restore every SCface surveillance probe,
then embed the restored face with the same extractor as everything else.

    python -m src.restore --method none        # pipeline check (no restoration)
    python -m src.restore --method gfpgan
    python -m src.restore --method codeformer --w 0.5

Pipeline per probe (no detector anywhere, so only the restoration differs):
  1. align the probe to the 512x512 FFHQ face template with the dataset's
     4 annotated landmarks (the input format both restorers expect);
  2. restore the 512x512 face (has_aligned mode);
  3. map the restored face to the ArcFace 112x112 template with the same
     landmarks (scaled into the 512 frame) and embed it with buffalo_l.
Output: work/restored_<tag>.npz  (feats in the order of datasets.scface L samples)
Restored crops of SCface subjects 001, 002, 045 and 102 -- the only ones the
release agreement allows in publications -- are saved for the paper figure.
"""
import argparse
import os
import sys

import cv2
import numpy as np

from . import datasets
from .extract import load_cfg, build_app, embed_aligned, _TEMPLATE4

# facexlib FFHQ 512 template: eyes, nose, mouth corners -> mouth centre = mean
_FFHQ5 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                   [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)
FFHQ4 = np.vstack([_FFHQ5[:3], _FFHQ5[3:].mean(0, keepdims=True)])
FIGURE_SUBJECTS = {1, 2, 45, 102}


def align512(img, lmk4):
    M, _ = cv2.estimateAffinePartial2D(lmk4.astype(np.float32), FFHQ4, method=cv2.LMEDS)
    return cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def to112(face512):
    M, _ = cv2.estimateAffinePartial2D(FFHQ4, _TEMPLATE4, method=cv2.LMEDS)
    return cv2.warpAffine(face512, M, (112, 112), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


class GFPGAN:
    def __init__(self, weights):
        from gfpgan import GFPGANer
        self.r = GFPGANer(model_path=weights, upscale=1, arch="clean", channel_multiplier=2, bg_upsampler=None)

    def __call__(self, face512):
        _, restored, _ = self.r.enhance(face512, has_aligned=True, only_center_face=True, paste_back=False)
        return restored[0]


class CodeFormer:
    def __init__(self, weights, repo, w):
        import torch
        sys.path.insert(0, repo)  # CodeFormer ships its own basicsr with the arch
        from basicsr.archs.codeformer_arch import CodeFormer as Net
        self.torch, self.w = torch, w
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                       connect_list=["32", "64", "128", "256"]).to(self.dev)
        self.net.load_state_dict(torch.load(weights, map_location="cpu")["params_ema"])
        self.net.eval()

    def __call__(self, face512):
        t = self.torch
        x = t.from_numpy(face512[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)
        x = ((x - 0.5) / 0.5).unsqueeze(0).to(self.dev)
        with t.no_grad():
            y = self.net(x, w=self.w, adain=True)[0]
        y = (y.squeeze(0).clamp(-1, 1) + 1) / 2
        return (y.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)


class Dump:
    """Pass 1 for restorers run as separate programs (DiffBIR, DifFace): write every
    aligned 512 face, in loop order, as <dir>/<index>.png and return it unchanged."""
    def __init__(self, d):
        self.d, self.i = d, 0
        os.makedirs(d, exist_ok=True)

    def __call__(self, face512):
        cv2.imwrite(os.path.join(self.d, f"{self.i:05d}.png"), face512)
        self.i += 1
        return face512


class FromDir:
    """Pass 2: return the restored face that the external program wrote for the
    same loop index (<dir>/<index>.png, resized to 512 if needed)."""
    def __init__(self, d):
        self.d, self.i = d, 0

    def __call__(self, face512):
        im = cv2.imread(os.path.join(self.d, f"{self.i:05d}.png"))
        assert im is not None, f"missing restored face {self.i:05d}.png in {self.d}"
        self.i += 1
        return im if im.shape[:2] == (512, 512) else cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)


METHODS = ["none", "gfpgan", "codeformer", "dump", "fromdir"]


def add_args(ap):
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--w", type=float, default=0.5, help="CodeFormer fidelity weight")
    ap.add_argument("--dir", default="", help="dump: folder to write; fromdir: folder of restored faces")
    ap.add_argument("--tag", default="", help="name of the output for --method fromdir (e.g. diffbir)")
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--weights_dir", default="/workspace/lqfr_research/weights")
    ap.add_argument("--codeformer_repo", default="/workspace/lqfr_research/tools/CodeFormer")


def make_restorer(a):
    """-> (tag, callable face512 -> face512)"""
    if a.method == "gfpgan":
        return "gfpgan", GFPGAN(os.path.join(a.weights_dir, "GFPGANv1.4.pth"))
    if a.method == "codeformer":
        return f"codeformer_w{a.w:g}", CodeFormer(os.path.join(a.weights_dir, "codeformer.pth"), a.codeformer_repo, a.w)
    if a.method == "dump":
        return "dump", Dump(a.dir)
    if a.method == "fromdir":
        assert a.tag, "--tag is required with --method fromdir"
        return a.tag, FromDir(a.dir)
    return "none", (lambda f: f)


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tag, restore = make_restorer(a)
    app = build_app(cfg["insightface_root"])

    probes = [s for s in datasets.scface(cfg["scface_root"]) if s["domain"] == "L"]
    fig_dir = os.path.join(cfg["work_dir"], "restored_examples", tag)
    os.makedirs(fig_dir, exist_ok=True)
    feats = []
    for i, s in enumerate(probes):
        img = cv2.imread(s["path"])
        f512 = align512(img, s["lmk"])
        r512 = restore(f512)
        feats.append(embed_aligned(app, to112(r512)))
        if s["subject"] in FIGURE_SUBJECTS:
            name = os.path.splitext(os.path.basename(s["path"]))[0]
            cv2.imwrite(os.path.join(fig_dir, f"{name}.png"), r512)
            if a.method == "none":
                cv2.imwrite(os.path.join(fig_dir, f"{name}_input.png"), f512)
        if i % 300 == 0:
            print(f"{tag}: {i}/{len(probes)}", flush=True)
    if tag == "dump":
        print("dumped", restore.i, "faces to", a.dir); return
    out = os.path.join(cfg["work_dir"], f"restored_{tag}.npz")
    np.savez(out, feats=np.stack(feats),
             subject=np.array([s["subject"] for s in probes]),
             cam=np.array([s["cam"] for s in probes]),
             dist=np.array([s["dist"] for s in probes]))
    print("saved", out)


if __name__ == "__main__":
    main()
