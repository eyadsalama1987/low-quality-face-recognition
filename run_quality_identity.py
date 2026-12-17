"""Does restoration raise image quality while moving the identity away?

For every SCface surveillance probe and every restorer, the restored 512 x 512
face is mapped to the ArcFace 112 x 112 template (as in src/restore.py) and
three quantities are measured:
  * sharpness: share of the face's variance lost when it is reduced to 20 x 20
    pixels and enlarged again (central 80 x 80 crop; higher = more fine detail);
  * AdaFace feature norm, the image-quality proxy of AdaFace IR-101;
  * identity: cosine (buffalo_l) to the subject's own gallery photograph, and
    cosine to the same probe passed through the pipeline without restoration
    (the control), i.e. how far the restored face has moved from the input.
Restored faces: GFP-GAN and CodeFormer are run again here (they are fast); the
diffusion models' outputs are read from the folders written by DiffBIR/DifFace;
the control is the dumped aligned input.

    python run_quality_identity.py
Output: results/quality_identity.md, results/raw/quality_identity.json
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from src import datasets
from src.extract import load_cfg, build_app, embed_aligned
from src.extract_adaface import load_adaface, embed as ada_embed
from src.restore import GFPGAN, CodeFormer, align512, to112

DIST = {1: "far (4.20 m)", 2: "middle (2.60 m)", 3: "close (1.00 m)"}


def sharpness(face112):
    g = cv2.cvtColor(face112, cv2.COLOR_BGR2GRAY).astype(np.float32)[16:96, 16:96]
    back = cv2.resize(cv2.resize(g, (20, 20), interpolation=cv2.INTER_AREA), (80, 80), interpolation=cv2.INTER_CUBIC)
    return float(np.mean((g - back) ** 2) / (np.var(g) + 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--weights_dir", default="/workspace/lqfr_research/weights")
    ap.add_argument("--codeformer_repo", default="/workspace/lqfr_research/tools/CodeFormer")
    ap.add_argument("--adaface_dir", default="/workspace/lqfr_research/models_ext/adaface_ir101_webface12m")
    ap.add_argument("--dirs", default="none=/root/rin/scface,diffbir=/root/rout/diffbir_scface,"
                                      "difface=/root/rout/difface_scface/restored_faces,osdface=/root/rout/osdface_scface,"
                                      "interlcm=/root/rout/interlcm_scface/restored_faces")
    ap.add_argument("--tags", default="", help="compute only these restorers (comma list) and cache them; "
                    "GFP-GAN and CodeFormer ship different basicsr packages, so they run in separate processes")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    dev = torch.device("cuda")
    app = build_app(cfg["insightface_root"])
    ada = load_adaface(a.adaface_dir, dev)
    S = datasets.scface(cfg["scface_root"])
    probes = [s for s in S if s["domain"] == "L"]
    gal = {s["subject"]: i for i, s in enumerate(S) if s["domain"] == "H"}
    feats = np.load(os.path.join(cfg["work_dir"], "scface_feats.npz"))["feats"]
    G = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    dist = np.array([s["dist"] for s in probes])
    own = np.stack([G[gal[s["subject"]]] for s in probes])

    folders = dict(kv.split("=") for kv in a.dirs.split(","))
    order = ["none", "gfpgan", "codeformer_w0.5", "diffbir", "difface", "osdface", "interlcm"]
    todo = a.tags.split(",") if a.tags else order
    per = {}
    for tag in order:
        cache = os.path.join(cfg["work_dir"], f"qi_{tag}.npz")
        if os.path.exists(cache):
            c = np.load(cache); per[tag] = {k: c[k] for k in c.files}; continue
        if tag not in todo:
            continue
        restore = None
        if tag == "codeformer_w0.5":
            restore = CodeFormer(os.path.join(a.weights_dir, "codeformer.pth"), a.codeformer_repo, 0.5)
        elif tag == "gfpgan":
            restore = GFPGAN(os.path.join(a.weights_dir, "GFPGANv1.4.pth"))
        faces = []
        for i, s in enumerate(probes):
            if tag in folders:
                r512 = cv2.imread(os.path.join(folders[tag], f"{i:05d}.png"))
                if r512.shape[:2] != (512, 512):
                    r512 = cv2.resize(r512, (512, 512), interpolation=cv2.INTER_AREA)
            else:
                r512 = restore(align512(cv2.imread(s["path"]), s["lmk"]))
            faces.append(to112(r512))
        E = np.stack([embed_aligned(app, f) for f in faces])
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        _, norms = ada_embed(ada, faces, dev)
        per[tag] = {"sharp": np.array([sharpness(f) for f in faces]), "adanorm": norms,
                    "genuine": np.sum(E * own, axis=1), "E": E}
        np.savez(cache, **per[tag])
        print(tag, "done", flush=True)
    if a.tags:
        return

    ctrl = per["none"]["E"]
    raw = {}
    lines = ["| Restorer | Distance | Sharpness | AdaFace norm | Cosine to own gallery photo | Cosine to unrestored probe | "
             "Spearman(Δ sharpness, Δ genuine cosine) |", "|---|---|---|---|---|---|---|"]
    for tag in order:
        p = per[tag]
        drift = np.sum(p["E"] * ctrl, axis=1)
        for dd in (1, 2, 3):
            m = dist == dd
            rho = (spearmanr(p["sharp"][m] - per["none"]["sharp"][m], p["genuine"][m] - per["none"]["genuine"][m])[0]
                   if tag != "none" else float("nan"))
            raw[f"{tag} | {dd}"] = {"sharp": p["sharp"][m].tolist(), "adanorm": p["adanorm"][m].tolist(),
                                    "genuine": p["genuine"][m].tolist(), "drift": drift[m].tolist(), "rho": rho}
            lines.append(f"| {tag} | {DIST[dd]} | {p['sharp'][m].mean():.3f} | {p['adanorm'][m].mean():.1f} | "
                         f"{p['genuine'][m].mean():.3f} | {drift[m].mean():.3f} | "
                         + ("–" if tag == "none" else f"{rho:.2f}") + " |")
    md = "\n".join(lines)
    os.makedirs("results/raw", exist_ok=True)
    json.dump(raw, open("results/raw/quality_identity.json", "w"))
    open("results/quality_identity.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
