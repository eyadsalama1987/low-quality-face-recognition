"""Fine-tuning baseline: is training the network better than the closed-form projections?

AdaFace IR-101 (WebFace12M; PyTorch, so it can be trained) is fine-tuned on the
50 training subjects of each SCface split and tested on the other 80, on the
same landmark-aligned faces and splits as everything else. Two variants:
  (a) clear only      : the training subjects' frontal mugshots (one per subject,
                        with flip / colour / shift augmentation)
  (b) clear + surveil : the mugshots and the surveillance images of the
                        training subjects (labelled cross-quality pairs)
Training: ArcFace margin head (s = 64, m = 0.5) on a new 50-class classifier;
the input layer and the first three stages are frozen and BatchNorm statistics
are kept (eval mode); the last stage and the output layer are trained with
AdamW for a FIXED budget chosen before seeing test results (300 steps,
batch 64, lr 1e-4 backbone / 1e-3 head). Reference rows: AdaFace raw and
AdaFace + proposed projections on the same splits.
Output: results/finetune.md, results/raw/finetune.json
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn

from src import datasets
from src.evaluate import evaluate
from src.extract import load_cfg, align_by_landmarks
from src.extract_adaface import load_adaface
from src.methods import CoupledDiscriminant, Raw, fit_cv
from src.raw import ci95
from run_scface import ALPHAS

dev = torch.device("cuda")
C = "confident_false_match@far=0.01"


def to_tensor(faces_bgr):
    b = np.stack([f[:, :, ::-1] for f in faces_bgr]).astype(np.float32) / 255.0
    return torch.from_numpy((b - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous()


def augment(x):
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = x * (1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)) \
        + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    dx, dy = np.random.randint(-4, 5, 2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3)).clamp(-1, 1)


@torch.no_grad()
def features(net, X, bs=256):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        f = net(X[i:i + bs].to(dev)).float()
        out.append(Fnn.normalize(f, dim=1).cpu())
    return torch.cat(out).numpy()


def finetune(model_dir, X, y, steps=300, bs=64, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    net = load_adaface(model_dir, dev)
    for p in net.parameters():
        p.requires_grad = False
    train_mods = [net.body[i] for i in range(len(net.body) - 3, len(net.body))] + [net.output_layer]
    params = [p for m in train_mods for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    classes = np.unique(y)
    yi = torch.as_tensor(np.searchsorted(classes, y), device=dev)
    W = torch.nn.Parameter(torch.randn(len(classes), 512, device=dev) * 0.01)
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-4}, {"params": [W], "lr": 1e-3}], weight_decay=5e-4)
    s, m = 64.0, 0.5
    Xd = X.to(dev)
    for step in range(steps):
        net.eval()                       # keep BatchNorm statistics frozen
        for mod in train_mods:
            mod.train()
            for bn in mod.modules():
                if isinstance(bn, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    bn.eval()
        idx = torch.randint(0, len(Xd), (bs,), device=dev)
        f = Fnn.normalize(net(augment(Xd[idx])).float(), dim=1)
        cos = f @ Fnn.normalize(W, dim=1).T
        t = yi[idx]
        theta = torch.acos(cos.gather(1, t[:, None]).clamp(-1 + 1e-6, 1 - 1e-6))
        logits = cos.scatter(1, t[:, None], torch.cos(theta + m))
        loss = Fnn.cross_entropy(s * logits, t)
        opt.zero_grad(); loss.backward(); opt.step()
    return net, float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--model_dir", default="/workspace/lqfr_research/models_ext/adaface_ir101_webface12m")
    ap.add_argument("--adaface_work", default="/workspace/lqfr_research/work_adaface")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    S = datasets.scface(cfg["scface_root"])
    faces = [align_by_landmarks(cv2.imread(s["path"]), s["lmk"]) for s in S]
    XT = to_tensor(faces)
    subj = np.array([s["subject"] for s in S]); dom = np.array([s["domain"] for s in S])
    dist = np.array([s["dist"] or 0 for s in S])
    ref = np.load(os.path.join(a.adaface_work, "scface_feats.npz"))
    assert (ref["subject"] == subj).all()
    XA = ref["feats"]
    H, L = dom == "H", dom == "L"
    subjects = np.unique(subj)
    table = {}

    def record(name, F, tr):
        for dd in (1, 2, 3, 0):
            sel = ~tr & L & ((dist == dd) if dd else True)
            r = evaluate(F[~tr & H], subj[~tr & H], F[sel], subj[sel]); r.pop("_roc")
            table.setdefault(f"{name} | {dd}", []).append({"rank1": r["rank1"], "cfm": r[C], "eer": r["eer"]})

    for seed in range(5):
        rng = np.random.default_rng(seed)
        train = set(rng.choice(subjects, 50, replace=False).tolist())
        tr = np.array([s in train for s in subj])
        record("AdaFace, raw features", XA, tr)
        ours, _ = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, XA[tr & H], subj[tr & H], XA[tr & L], subj[tr & L], seed=seed)
        P = np.zeros_like(XA); P[H] = ours.transform_h(XA[H]); P[L] = ours.transform_l(XA[L])
        record("AdaFace + proposed projections", P, tr)
        for name, sel in (("Fine-tuned on clear images only", tr & H), ("Fine-tuned on clear + surveillance images", tr)):
            net, loss = finetune(a.model_dir, XT[np.where(sel)[0]], subj[sel], seed=seed)
            F = features(net, XT)
            record(name, F, tr)
            print(f"split {seed} {name}: final loss {loss:.3f}", flush=True)
            del net; torch.cuda.empty_cache()

    os.makedirs("results/raw", exist_ok=True)
    json.dump(table, open("results/raw/finetune.json", "w"), indent=1)
    names = {1: "far (4.20 m)", 2: "middle (2.60 m)", 3: "close (1.00 m)", 0: "all distances"}
    lines = ["| Method | Distance | Rank-1 | EER | CFM |", "|---|---|---|---|---|"]
    for key, runs in table.items():
        name, dd = key.rsplit(" | ", 1)
        cells = []
        for k in ("rank1", "eer", "cfm"):
            mm, hh = ci95([r[k] for r in runs]); cells.append(f"{100 * mm:.1f} ± {100 * hh:.1f}")
        lines.append(f"| {name} | {names[int(dd)]} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    open("results/finetune.md", "w", encoding="utf-8").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
