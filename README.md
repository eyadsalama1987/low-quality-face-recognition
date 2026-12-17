# Low-Quality Face Recognition via Feature-Space Calibration: An Alternative to Generative Face Restoration

Eyad Salama, Mohammed Alhanjouri. Department of Computer Engineering, Islamic University of Gaza, Palestine.

Code and per-split results for the paper of the same title (under review). No images, face
embeddings or model weights are included (see *Data* below).

## Main results (SCface, 50 training / 80 test subjects, five random splits, 95% CI)

| Probes at 4.20 m | Rank-1 | Confident false matches |
|---|---|---|
| InsightFace buffalo_l, raw features | 91.1 ± 2.9% | 5.6% |
| **Coupled discriminant projections (proposed)** | **95.6 ± 0.5%** | **3.1%** |
| Proposed, learned without labelled surveillance images (self-calibration) | 95.1 ± 0.9% | 3.2% |
| Proposed, three surveillance images averaged | 99.9% | 0.1% |
| Same-pipeline control (enlarge and reduce, no restoration) | 87.2% | 8.0% |
| OSDFace / GFP-GAN / InterLCM / DifFace / CodeFormer / DiffBIR | 76.5 / 62.1 / 61.2 / 58.5 / 55.8 / 40.8% | 16.5–35.0% |

- All six generative restorers lowered accuracy below the same-pipeline control on SCface, XQLFW and TinyFace; with the multi-step diffusion restorers the best-matching identity changed with the random seed for 61–75% of the far-distance probes.
- With 3,743 distractor identities added to the gallery, the projections reached 65.8% against 51.7% for the raw features and 63.0% for WCCN; learned without labels, 62.4% against 53.1% for WCCN.
- The gains held with automatic detector alignment and with a second extractor (AdaFace IR-101). The projections were neutral on FRMDB (pose gap) and TinyFace (low-quality gallery).

## Idea

The gallery holds one clear frontal photograph per person; the probe is a small surveillance
face. Instead of restoring the image, the deep features are corrected: each domain gets its own
mean, and one shared matrix W = S^(−1/2) (S a shrunk cross-domain within-class scatter) is applied
to both, so no dimension is discarded. W can be learned from the system's own confident matches
(self-calibration), without labelled surveillance images.

## Data (NOT in this repository)

| Dataset | Role | Access |
|---|---|---|
| SCface | Main: 130 subjects; surveillance cameras at 3 distances, plus a frontal mugshot | Release agreement (University of Zagreb). **Must not be redistributed.** |
| XQLFW | Cross-quality verification pairs | https://martlgap.github.io/xqlfw |
| FRMDB | Mugshots vs surveillance cameras, 67 subjects | https://github.com/airtlab/face-recognition-from-mugshots-database |
| TinyFace | Native low-resolution faces, 1:N with 153,428 distractors | https://qmul-tinyface.github.io |

`results/raw/` holds only per-split metric values.

## Layout

```
configs/paths.yaml      dataset and work paths (edit per machine)
src/datasets.py         SCface and XQLFW readers
src/extract.py          alignment and 512-d embeddings (InsightFace buffalo_l)
src/extract_adaface.py  the same with AdaFace IR-101
src/methods.py          PCA, joint LDA, WCCN, coupled discriminant projections (proposed)
src/evaluate.py         rank-k, EER, TAR at FAR, confident false matches at an exact FAR
src/restore*.py         GFP-GAN / CodeFormer restoration; dump / read-back for external restorers
restoration_diffusion/  scripts that ran DiffBIR, DifFace, OSDFace and InterLCM (see its README)
run_*.py, run_*.sh      one script per experiment; each writes results/<name>.md and results/raw/<name>.json
results/                result tables (*.md) and per-split values (raw/*.json)
demo/app.py             local demonstration page
```

## Required acknowledgement (SCface agreement)

> Portions of the research in this paper use the SCface database of facial images. Credit is hereby given to the University of Zagreb, Faculty of Electrical Engineering and Computing for providing the database of facial images.

M. Grgic, K. Delac, S. Grgic, "SCface – surveillance cameras face database," *Multimedia Tools and Applications*, vol. 51, no. 3, pp. 863–879, 2011.
