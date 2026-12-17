# Numbers in the paper that are not rows of the other results files

| Statement in the paper | Source |
|---|---|
| Detector found a face in 2,079 of 2,080 SCface images (Sec. 3.2) | `detected` array in work/scface_feats.npz (`detected.sum()` = 2079); printed by run_detector_variant.sh |
| Selected alpha per split 0.7, 0.5, 0.7, 0.8, 0.8 (seeds 0-4; not stated in the paper) | fit_cv in run_scface.py, seeds 0-4 (re-computed from work/scface_feats.npz) |
| Self-calibration pseudo-labels all correct; 225 / 375 / 525 kept for p = 0.3 / 0.5 / 0.7, rounds 1 and 2 (Sec. 4.3) | run_selfcal.py log: "pseudo-label precision p=... round ...: 1.000" for every p and round |
| Same with detector alignment (Sec. 4.6) | run_selfcal.py log under run_detector_variant.sh: precision 1.000 for every p and round |
| Fig. 2: similarity lower after restoration in all 12 restored probes; true identity not at rank 1 in four | paper/fig_examples.py output (values printed under each image of Fig. 2) |
| alpha = 0.7 selected on SCface for XQLFW (Sec. 4.5) | run_xqlfw.py, fit_cv seed 0 on all 130 SCface subjects |

## CFM threshold correction (17 November 2026)

`src/evaluate.py` now takes the FAR = 1% operating point from the full ROC (`roc_curve(..., drop_intermediate=False)`): the threshold is the lowest score at which the share of impostor pairs scoring at or above it does not exceed 1%, and a probe whose top-1 score equals the threshold is accepted. EER and AUC still use the default ROC, so EER, the cross-validated choice of alpha and every rank-1 value are unchanged; only CFM changed (TAR was identical). All CFM values in the paper were recomputed from the stored features without re-extraction, restoration or training.

Files that still hold CFM under the earlier threshold (not used for any CFM value in the paper): `results/frmdb.md`, `results/raw/frmdb.json`, `results/scface_adaptive.md`, `results/raw/scface_adaptive.json`, `results/finetune.md`, `results/raw/finetune.json`. The fine-tuned networks' features were not stored, so their CFM is reported as "–" in Table 6 and Table S9.
