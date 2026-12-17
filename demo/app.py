"""Personal test page (Gradio), run on the pod and opened through an SSH tunnel.
NOT for public sharing: it shows SCface images (release agreement).

Upload a face image, choose a gallery (SCface mugshots, or your own clear photos),
and see, in plain Arabic: the raw features; the four generative restorers side by side
(GFP-GAN and CodeFormer run live; DiffBIR and DifFace read from the outputs saved for every
SCface probe, with the reruns under other random seeds); and the proposed projections,
self-calibration, domain centring and WCCN, each with the rank of the correct person.

    python demo/app.py            # serves on 127.0.0.1:7860
"""
import os
import re
import sys

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import datasets  # noqa: E402
from src.extract import load_cfg, build_app, embed_aligned  # noqa: E402
from src.embed_extra import detect_kps  # noqa: E402
from src.methods import CoupledDiscriminant, WCCN, fit_cv, l2n  # noqa: E402
from run_selfcal import ALPHA as SC_ALPHA, fit_pseudo, pseudo_label  # noqa: E402
from src.restore import GFPGAN, _FFHQ5  # noqa: E402
from src.restore_xqlfw import ARCFACE5  # noqa: E402
from insightface.utils import face_align  # noqa: E402

ALPHAS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
cfg = load_cfg("configs/paths.yaml")
app = build_app(cfg["insightface_root"])
gfpgan = GFPGAN("/workspace/lqfr_research/weights/GFPGANv1.4.pth")


def _load_codeformer(weights, repo, w=0.5):
    """CodeFormer ships its own basicsr; GFP-GAN already imported the pip one, so the two
    CodeFormer arch files are loaded from the repository by path."""
    import importlib.util
    import torch
    for name in ("vqgan_arch", "codeformer_arch"):
        spec = importlib.util.spec_from_file_location(f"basicsr.archs.{name}", f"{repo}/basicsr/archs/{name}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = sys.modules["basicsr.archs.codeformer_arch"].CodeFormer(
        dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"]).to(dev)
    net.load_state_dict(torch.load(weights, map_location="cpu")["params_ema"]); net.eval()

    def run(face512):
        x = torch.from_numpy(face512[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)
        x = ((x - 0.5) / 0.5).unsqueeze(0).to(dev)
        with torch.no_grad():
            y = net(x, w=w, adain=True)[0]
        y = (y.squeeze(0).clamp(-1, 1) + 1) / 2
        return (y.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
    return run


codeformer = _load_codeformer("/workspace/lqfr_research/weights/codeformer.pth", "/workspace/lqfr_research/tools/CodeFormer")
DOWN, _ = cv2.estimateAffinePartial2D(_FFHQ5, ARCFACE5, method=cv2.LMEDS)

# Fair setting, as in the paper (split 0): projections fitted on 50 training
# subjects only; the SCface gallery holds the other 80 (test) subjects.
# All SCface features are computed with the same automatic pipeline that is
# applied to an uploaded image (detector alignment), so the example lists below
# match exactly what the page shows.
SAMPLES = datasets.scface(cfg["scface_root"])
subj = np.array([s["subject"] for s in SAMPLES]); dom = np.array([s["domain"] for s in SAMPLES])
dist = np.array([s["dist"] or 0 for s in SAMPLES])
H, L = dom == "H", dom == "L"


def _embed_path(path):
    from PIL import Image  # decode like Gradio does for uploads (PIL), then RGB -> BGR
    img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
    k = detect_kps(app, img)
    face = face_align.norm_crop(img, k.astype(np.float32), 112) if k is not None \
        else cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
    return embed_aligned(app, face)


X = np.stack([_embed_path(s["path"]) for s in SAMPLES])
print("SCface features (detector pipeline) ready", X.shape, flush=True)
_rng = np.random.default_rng(0)
TRAIN = set(_rng.choice(np.unique(subj), 50, replace=False).tolist())
tr = np.array([s in TRAIN for s in subj])
PROJ, ALPHA = fit_cv(lambda g: CoupledDiscriminant(alpha=g), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=0)
CENT = CoupledDiscriminant(alpha=1.0).fit(X[tr & H], subj[tr & H], X[tr & L], subj[tr & L])
WC, WC_ALPHA = fit_cv(lambda g: WCCN(alpha=g), ALPHAS, X[tr & H], subj[tr & H], X[tr & L], subj[tr & L], seed=0)
# self-calibration: unlabelled surveillance images of the training subjects, matched to all 130 mugshots
_pool = X[tr & L]
_keep, _lab = pseudo_label(l2n(X[H]), subj[H], l2n(_pool), 0.5)
SELF = fit_pseudo(X[H], subj[H], _pool, _keep, _lab, SC_ALPHA, l2n(_pool).mean(0))
print("models ready: alpha", ALPHA, "WCCN alpha", WC_ALPHA, flush=True)
mug = {s["subject"]: s["path"] for s in SAMPLES if s["domain"] == "H"}
g = ~tr & H
SC_G = {"feats": X[g], "names": [f"SCface {s:03d}" for s in subj[g]],
        "images": [cv2.imread(mug[s])[:, :, ::-1] for s in subj[g]]}


def _top1(Gf, P):
    return np.argmax(l2n(P) @ l2n(Gf).T, axis=1)


p = ~tr & L
gid = subj[g]
raw_ok = gid[_top1(X[g], X[p])] == subj[p]
prj_ok = gid[_top1(PROJ.transform_h(X[g]), PROJ.transform_l(X[p]))] == subj[p]
names_p = [os.path.basename(SAMPLES[i]["path"]) for i in np.where(p)[0]]
dist_p = dist[p]


def _lst(mask):
    idx = sorted(np.where(mask)[0], key=lambda i: (dist_p[i], names_p[i]))
    return ", ".join(f"`{names_p[i]}`" for i in idx[:40]) + (" …" if len(idx) > 40 else "")


NL = chr(10)
EXAMPLES = (f"**الإعداد العادل:** المصفوفة تعلّمت من 50 شخصًا فقط، والمعرض هو الأشخاص الـ 80 الآخرون، "
            f"وصور البحث من هؤلاء الـ 80 فقط. من {int(p.sum())} صورة بحث:" + NL + NL
            + f"✅ **النموذج وحده أخطأ وطريقتنا أصابت ({int((~raw_ok & prj_ok).sum())} صورة):** " + _lst(~raw_ok & prj_ok) + NL + NL
            + f"⚠️ **النموذج وحده أصاب وطريقتنا أخطأت ({int((raw_ok & ~prj_ok).sum())} صورة):** " + _lst(raw_ok & ~prj_ok) + NL + NL
            + f"❌ **أخطأ الاثنان ({int((~raw_ok & ~prj_ok).sum())} صورة):** " + _lst(~raw_ok & ~prj_ok) + NL + NL
            + "أول 3 أرقام في اسم الملف هي رقم الشخص الصحيح، وآخر رقم هو المسافة (1 = بعيدة 4.2 م).")


def detail_score(face112):
    g = cv2.cvtColor(face112, cv2.COLOR_BGR2GRAY).astype(np.float32)[16:96, 16:96]
    back = cv2.resize(cv2.resize(g, (20, 20), interpolation=cv2.INTER_AREA), (80, 80), interpolation=cv2.INTER_CUBIC)
    return float(np.mean((g - back) ** 2) / (np.var(g) + 1e-6))


def face_of(img_bgr):
    k = detect_kps(app, img_bgr)
    if k is None:
        return None, None
    return face_align.norm_crop(img_bgr, k.astype(np.float32), 112), k


def build_own_gallery(files):
    if not files:
        return None, "لم تُرفع صور للمعرض."
    feats, names, imgs, skipped = [], [], [], []
    for f in files:
        path = f if isinstance(f, str) else f.name
        img = cv2.imread(path)
        face, _ = face_of(img) if img is not None else (None, None)
        if face is None:
            skipped.append(os.path.basename(path)); continue
        feats.append(embed_aligned(app, face)); names.append(os.path.splitext(os.path.basename(path))[0])
        imgs.append(img[:, :, ::-1])
    if not feats:
        return None, "لم يُعثر على وجه في أي صورة."
    msg = f"معرض خاص: {len(feats)} صورة." + (f" لم يُعثر على وجه في: {', '.join(skipped)}" if skipped else "")
    return {"feats": np.stack(feats), "names": names, "images": imgs}, msg


def top5(G, q, transform=None, truth=""):
    Gf = G["feats"]
    if transform is not None:
        Gf, q = transform[0](Gf), transform[1](q[None])[0]
    s = l2n(Gf) @ (q / np.linalg.norm(q))
    order = np.argsort(-s)
    best = order[0]
    other = next((i for i in order[1:] if G["names"][i] != G["names"][best]), None)
    gap = float(s[best] - s[other]) if other is not None else None
    t = truth.strip()
    match = lambda name: bool(t) and (name == f"SCface {t.zfill(3)}" or name == t)
    items = [(G["images"][i], ("✅ " if match(G["names"][i]) else "") + f"{G['names'][i]} — {s[i]:.3f}") for i in order[:5]]
    lines = [f"{r + 1}. {'✅ ' if match(G['names'][i]) else ''}{G['names'][i]} — {s[i]:.3f}" for r, i in enumerate(order[:5])]
    rank = None
    if t:
        ranks = [r for r, i in enumerate(order) if match(G["names"][i])]
        rank = ranks[0] + 1 if ranks else None
        lines.append(f"**الشخص الصحيح في المرتبة {rank} من {len(order)}**" if ranks else "**الشخص الصحيح غير موجود في المعرض**")
    summ = {"top": G["names"][best], "score": float(s[best]), "gap": gap, "rank": rank, "n": len(order)}
    return items, gap, "\n".join(lines), summ


def label(gap, text=""):
    return text


NLc = chr(10)
KEEP = "/workspace/lqfr_research/restored_keep"
# probe index used when the diffusion restorers were run (loop order of the SCface probes)
PROBE_IDX = {os.path.basename(s["path"]): i for i, s in enumerate([s for s in SAMPLES if s["domain"] == "L"])}
DIFF_DIRS = {"diffbir": [f"{KEEP}/diffbir_scface", f"{KEEP}/diffbir_s1", f"{KEEP}/diffbir_s2"],
             "difface": [f"{KEEP}/difface_scface/restored_faces", f"{KEEP}/difface_s1/restored_faces",
                         f"{KEEP}/difface_s2/restored_faces"]}

RESTORERS = [
    ("gfp", "GFP-GAN", "يعيد رسم الوجه كاملاً بشبكة توليد وجوه (GAN) تعلّمت من آلاف الوجوه الواضحة."),
    ("cf", "CodeFormer", "يركّب وجهاً واضحاً من «قاموس» قطع وجوه محفوظة، ويحاول الموازنة بين الوضوح والشبه بالصورة الأصلية."),
    ("diffbir", "DiffBIR", "من نماذج الانتشار الحديثة: يبدأ من تشويش عشوائي ويرسم وجهاً جديداً خطوة بعد خطوة، فيعطي أوضح وجه وأكثره اختلاقاً."),
    ("difface", "DifFace", "انتشار أيضاً: يرمّم الوجه ترميماً أولياً، ثم يعيد رسمه بنموذج انتشار ليبدو طبيعياً."),
]
OURS = [
    ("prop", "طريقتنا", "التصحيح الكامل: إزالة انحراف الكاميرا وتقوية الملامح الثابتة، متعلَّم من 50 شخصاً."),
    ("self", "طريقتنا بالتعلّم الذاتي", "الطريقة نفسها، لكنها تعلّمت انحراف الكاميرا من الصور التي عرفها النظام بثقة، دون أن يخبرها أحد بأسماء الأشخاص."),
    ("cent", "الخطوة الأولى من طريقتنا وحدها", "إزالة انحراف الكاميرا العام فقط، وهي لا تحتاج أي أسماء."),
    ("wccn", "WCCN (طريقة معروفة للمقارنة)", "طريقة إحصائية قديمة تشبه طريقتنا، وضعناها للمقارنة."),
]
ALL = [("raw", "النموذج وحده")] + [(k, n) for k, n, _ in RESTORERS] + [(k, n) for k, n, _ in OURS]

RESTORE_HINT = ("**ما هو الترميم؟** برنامج ذكاء اصطناعي يأخذ وجه الكاميرا الضبابي ويرسم بدلاً منه وجهاً واضحاً. "
                "لكنه لا يعرف ملامح الشخص الحقيقية، فيكمل ما ضاع من خياله، مما تعلّمه من وجوه أشخاص آخرين. "
                "لذلك تبدو الصورة أجمل للعين، لكنها قد تصبح أقرب إلى شخص آخر. "
                "نرمّم الصورة أولاً، ثم نعطيها للنموذج نفسه ليبحث بها.")
OURS_HINT = ("**ما هي طريقتنا؟** لا نلمس الصورة ولا نرسم أي ملمح. "
             "النموذج يحوّل كل وجه إلى «بصمة رقمية» من 512 رقماً، ويقارن البصمات ببعضها. "
             "وكاميرا المراقبة تُحدث في البصمة انحرافاً ثابتاً بسبب البعد والإضاءة وضعف الدقة، "
             "فتبتعد بصمة الشخص عن بصمة صورته الواضحة. تعلّمنا شكل هذا الانحراف من صور 50 شخصاً فقط، "
             "ثم نصحّحه في بصمة أي صورة جديدة قبل البحث. النتيجة: الصورة نفسها، لكن بصمتها صارت أقرب إلى صاحبها الحقيقي.")


def _verdict(s, truth):
    if s is None:
        return "غير متوفر لهذه الصورة."
    if not truth:
        return f"وضع في المرتبة الأولى: **{s['top']}**"
    if s["rank"] == 1:
        return f"### ✅ أصاب{NLc}الشخص الصحيح في **المرتبة 1** من {s['n']}"
    rk = f"**المرتبة {s['rank']}** من {s['n']}" if s["rank"] else "غير موجود في المعرض"
    return f"### ❌ أخطأ{NLc}وضع **{s['top']}** أولاً، والشخص الصحيح في {rk}"


def _summary(res, truth):
    if not truth:
        return "**لم يُحدَّد الشخص الصحيح.** ارفع ملفاً من SCface باسمه الأصلي (مثل 045_cam4_1.jpg) أو اكتب رقمه."
    ok = lambda k: res.get(k) is not None and res[k][3]["rank"] == 1
    rk = lambda k: "–" if res.get(k) is None else (res[k][3]["rank"] or "–")
    rows = [f"| {n} | {'✅' if ok(k) else ('–' if res.get(k) is None else '❌')} | {rk(k)} |" for k, n in ALL]
    n_rest = sum(ok(k) for k, _, _ in RESTORERS if res.get(k) is not None)
    n_rest_all = sum(1 for k, _, _ in RESTORERS if res.get(k) is not None)
    return (f"**الشخص الصحيح: SCface {truth.zfill(3)}**{NLc}{NLc}"
            f"النموذج وحده: {'✅ أصاب' if ok('raw') else '❌ أخطأ'} — المرمّمات: أصاب {n_rest} من {n_rest_all} — "
            f"طريقتنا: {'✅ أصابت' if ok('prop') else '❌ أخطأت'}{NLc}{NLc}"
            "| الطريقة | النتيجة | مرتبة الشخص الصحيح من 80 |" + NLc + "|---|---|---|" + NLc + NLc.join(rows))


def _restore(fn, img, k):
    M, _ = cv2.estimateAffinePartial2D(k.astype(np.float32), _FFHQ5, method=cv2.LMEDS)
    f512 = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    r512 = fn(f512)
    return r512, _embed512(r512)


def _embed512(r512):
    r112 = cv2.warpAffine(r512, DOWN, (112, 112), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return embed_aligned(app, r112)


def _saved_diffusion(key, fname, G, truth):
    """DiffBIR / DifFace outputs saved for every SCface probe (default seed), plus the
    reruns with seeds 1 and 2 for the far-distance probes."""
    i = PROBE_IDX.get(fname)
    if i is None:
        return None, None, ""
    tops, first = [], None
    for j, d in enumerate(DIFF_DIRS[key]):
        pth = os.path.join(d, f"{i:05d}.png")
        if not os.path.exists(pth):
            continue
        r512 = cv2.imread(pth)
        if r512.shape[:2] != (512, 512):
            r512 = cv2.resize(r512, (512, 512), interpolation=cv2.INTER_AREA)
        out = top5(G, _embed512(r512), truth=truth)
        if j == 0:
            first = (r512[:, :, ::-1], out)
        tops.append(out[3]["top"])
    note = ""
    if len(tops) > 1:
        same = len(set(tops)) == 1
        note = (f"أعدنا تشغيله على الصورة نفسها {len(tops)} مرات بأرقام عشوائية مختلفة، فكان الأول: "
                + "، ".join(tops) + (" (ثابت)" if same else " — **تغيّر الشخص من مرة لأخرى**"))
    return (first[0] if first else None), (first[1] if first else None), note


def run(query_path, gallery_choice, own_state, truth, use_restore=True):
    n_out = 3 + 1 + 2 + len(RESTORERS) * 4 + len(OURS) * 2
    blank = [None, "ارفع صورة.", ""] + [None] * (n_out - 3)
    if not query_path:
        return blank
    from PIL import Image
    query_img = np.array(Image.open(query_path).convert("RGB"))
    fname = os.path.basename(str(query_path))
    m_ = re.match(r"(\d{3})_cam\d_\d", fname)
    truth = (truth or "").strip() or (m_.group(1) if m_ else "")
    img = query_img[:, :, ::-1].copy()
    face, k = face_of(img)
    if face is None:
        blank[1] = "لم يُعثر على وجه في الصورة."
        return blank
    G = own_state if gallery_choice == "معرضي الخاص" and own_state else SC_G
    q = embed_aligned(app, face)
    det = detail_score(face)
    qual = "ضعيفة" if det < 0.035 else ("جيدة" if det >= 0.07 else "متوسطة")
    info = f"جودة الوجه: {qual} — المعرض: {len(G['names'])} شخصاً"
    res = {"raw": top5(G, q, truth=truth),
           "prop": top5(G, q, (PROJ.transform_h, PROJ.transform_l), truth=truth),
           "self": top5(G, q, (SELF.transform_h, SELF.transform_l), truth=truth),
           "cent": top5(G, q, (CENT.transform_h, CENT.transform_l), truth=truth),
           "wccn": top5(G, q, (WC.transform_h, WC.transform_l), truth=truth)}
    rimg, notes = {}, {}
    if use_restore:
        for key, fn in (("gfp", gfpgan), ("cf", codeformer)):
            r512, qr = _restore(fn, img, k)
            res[key] = top5(G, qr, truth=truth); rimg[key] = r512[:, :, ::-1]
        if G is SC_G:
            for key in ("diffbir", "difface"):
                im, out, note = _saved_diffusion(key, fname, G, truth)
                if out is not None:
                    res[key], rimg[key], notes[key] = out, im, note
    out = [face[:, :, ::-1], info, _summary(res, truth)]
    out += [_verdict(res["raw"][3], truth), res["raw"][0], res["raw"][2]]
    for key, _, _ in RESTORERS:
        r = res.get(key)
        miss = ("الترميم متوقف." if not use_restore else
                "DiffBIR وDifFace يحتاجان دقائق لكل صورة، فنتائجهما محفوظة مسبقاً لصور SCface فقط." if key in ("diffbir", "difface") else "")
        out += [rimg.get(key), _verdict(r[3], truth) if r else miss, r[0] if r else [], notes.get(key, "")]
    for key, _, _ in OURS:
        out += [_verdict(res[key][3], truth), res[key][0]]
    return out


with gr.Blocks(title="ترميم الصورة أم تصحيح البصمة؟") as ui:
    gr.Markdown("# ترميم الصورة أم تصحيح البصمة؟\n"
                "تجربة عملية على وجوه كاميرات المراقبة (SCface). المعرض فيه 80 شخصاً لم تتعلّم منهم أي طريقة. "
                "للعرض على المشرف فقط، ولا تُنشر هذه الصفحة.")
    with gr.Accordion("النتيجة الكاملة على 400 صورة من كاميرات المراقبة (وليس على صورة واحدة)", open=True):
        gr.Markdown(
            "المثال الواحد قد ينجح فيه الترميم بالصدفة، لذلك هذه هي النتيجة على كل صور المسافة البعيدة (4.20 م) "
            "لـ 80 شخصاً، في خمسة تقسيمات مختلفة:" + NLc + NLc +
            "| الطريقة | من كل 100 صورة يتعرّف صحيحاً على | يشير بثقة إلى شخص خطأ في |" + NLc +
            "|---|---|---|" + NLc +
            "| النموذج وحده على الصورة الأصلية | 91 | 6 |" + NLc +
            "| النموذج وحده بعد تكبير الصورة كما يفعل الترميم، دون ترميم (مرجع المرمّمات) | 87 | 8 |" + NLc +
            "| GFP-GAN | 62 | 24 |" + NLc +
            "| CodeFormer | 56 | 29 |" + NLc +
            "| DifFace | 59 | 27 |" + NLc +
            "| DiffBIR | 41 | 35 |" + NLc +
            "| **طريقتنا** | **96** | **3** |" + NLc + NLc +
            "وعند إعادة تشغيل DiffBIR وDifFace على الصورة نفسها بأرقام عشوائية مختلفة، "
            "تغيّر الشخص الذي يتعرّف عليه النظام في 61% إلى 75% من الصور.")
    own = gr.State(None)
    with gr.Row():
        with gr.Column(scale=2):
            q = gr.Image(label="صورة البحث (من كاميرا المراقبة)", type="filepath", height=230)
            truth = gr.Textbox(label="رقم الشخص الصحيح: يُقرأ تلقائياً من اسم ملف SCface (مثل 045_cam4_1.jpg)", value="")
            use_r = gr.Checkbox(value=True, label="تشغيل المرمّمات الأربعة للمقارنة")
            btn = gr.Button("ابحث", variant="primary")
        with gr.Column(scale=1):
            face = gr.Image(label="الوجه كما يراه النظام (112×112)", height=200)
            info = gr.Markdown()
        with gr.Column(scale=3):
            gr.Markdown("## الخلاصة")
            summary = gr.Markdown()

    gr.Markdown("---\n## أولاً: النموذج وحده (بدون أي تعديل)\nنبحث بالصورة كما هي، وهذا هو المرجع الذي نقارن به.")
    with gr.Row():
        with gr.Column(scale=1):
            raw_v = gr.Markdown()
        with gr.Column(scale=3):
            raw_g = gr.Gallery(columns=5, height=180, show_label=False)
            raw_t = gr.Markdown(visible=False)

    gr.Markdown("---\n## ثانياً: ترميم الصورة بالذكاء الاصطناعي (4 مرمّمات)\n" + RESTORE_HINT)
    r_out = []
    with gr.Row():
        for key, name, hint in RESTORERS:
            with gr.Column():
                gr.Markdown(f"### {name}\n<small>{hint}</small>")
                im = gr.Image(show_label=False, height=200)
                v = gr.Markdown()
                gal = gr.Gallery(columns=3, height=130, show_label=False, rows=1)
                nt = gr.Markdown()
                r_out += [im, v, gal, nt]

    gr.Markdown("---\n## ثالثاً: طريقتنا — تصحيح البصمة بدل ترميم الصورة\n" + OURS_HINT)
    o_out = []
    for r in range(0, len(OURS), 2):
        with gr.Row():
            for key, name, hint in OURS[r:r + 2]:
                with gr.Column():
                    gr.Markdown(f"### {name}\n<small>{hint}</small>")
                    v = gr.Markdown()
                    gal = gr.Gallery(columns=5, height=150, show_label=False)
                    o_out += [v, gal]

    with gr.Accordion("خيارات أخرى: معرض خاص وأمثلة جاهزة", open=False):
        choice = gr.Radio(["SCface (80 شخصًا للاختبار)", "معرضي الخاص"], value="SCface (80 شخصًا للاختبار)", label="المعرض")
        files = gr.File(label="معرضي الخاص: صور واضحة (اسم الملف = اسم الشخص)", file_count="multiple")
        gal_msg = gr.Markdown()
        gr.Markdown(EXAMPLES)
    files.change(build_own_gallery, files, [own, gal_msg])
    btn.click(run, [q, choice, own, truth, use_r], [face, info, summary, raw_v, raw_g, raw_t] + r_out + o_out)

ui.launch(server_name="127.0.0.1", server_port=7860, share=False)
