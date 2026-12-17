# WCCN beside the proposed projections (adaface)

Pseudo-label precision: all distances 100.0% (min 100.0%), 4.20 m only 100.0% (min 100.0%), among distractors 100.0% (min 100.0%)

## A. SCface (mean ± 95% CI over 5 splits)

| Method | Probes | Rank-1 | EER | CFM |
|---|---|---|---|---|
| Raw features | 4.20 m | 93.1 ± 1.7 | 3.1 ± 0.5 | 4.6 ± 0.9 |
| Raw features | all | 97.7 ± 0.6 | 1.9 ± 0.3 | 1.3 ± 0.2 |
| Proposed, labelled pairs | 4.20 m | 95.7 ± 1.5 | 1.9 ± 0.5 | 3.1 ± 0.9 |
| Proposed, labelled pairs | all | 98.6 ± 0.5 | 1.3 ± 0.2 | 0.9 ± 0.2 |
| WCCN, labelled pairs | 4.20 m | 95.9 ± 1.7 | 1.9 ± 0.6 | 3.1 ± 1.4 |
| WCCN, labelled pairs | all | 98.6 ± 0.6 | 1.4 ± 0.3 | 0.9 ± 0.4 |
| Self-calibration, proposed | 4.20 m | 95.1 ± 1.7 | 2.1 ± 0.4 | 3.4 ± 1.2 |
| Self-calibration, proposed | all | 98.4 ± 0.6 | 1.4 ± 0.1 | 1.0 ± 0.3 |
| Self-calibration, WCCN | 4.20 m | 94.3 ± 1.7 | 2.6 ± 0.6 | 4.0 ± 1.5 |
| Self-calibration, WCCN | all | 98.1 ± 0.6 | 1.4 ± 0.2 | 1.3 ± 0.5 |
| Self-calibration (4.20 m pool), proposed | 4.20 m | 94.9 ± 1.5 | 2.4 ± 0.6 | 3.5 ± 1.4 |
| Self-calibration (4.20 m pool), proposed | all | 98.3 ± 0.5 | 1.3 ± 0.1 | 1.1 ± 0.4 |
| Self-calibration (4.20 m pool), WCCN | 4.20 m | 94.7 ± 1.7 | 2.2 ± 0.5 | 4.0 ± 1.3 |
| Self-calibration (4.20 m pool), WCCN | all | 98.2 ± 0.6 | 1.6 ± 0.2 | 1.0 ± 0.2 |

alpha selected per split (proposed / WCCN): 0.8/0.9; 0.7/0.5; 0.9/0.9; 0.7/0.8; 0.5/0.7

## B. SCface 4.20 m with distractors

| Method | Gallery | Rank-1 | Rank-10 | CFM |
|---|---|---|---|---|
| Raw features | 80 | 93.1 ± 1.7 | 99.5 ± 0.4 | 4.6 ± 0.9 |
| Proposed, labelled pairs | 80 | 95.7 ± 1.5 | 99.8 ± 0.3 | 3.1 ± 0.9 |
| WCCN, labelled pairs | 80 | 95.9 ± 1.7 | 99.8 ± 0.2 | 3.1 ± 1.4 |
| Self-calibration among distractors, proposed | 80 | 95.1 ± 1.2 | 99.7 ± 0.3 | 3.6 ± 1.1 |
| Self-calibration among distractors, WCCN | 80 | 94.3 ± 1.3 | 99.5 ± 0.3 | 4.0 ± 1.4 |
| Proposed, 3 images fused | 80 | 99.9 ± 0.1 | 100.0 ± 0.0 | 0.1 ± 0.1 |
| WCCN, 3 images fused | 80 | 100.0 ± 0.1 | 100.0 ± 0.0 | 0.1 ± 0.1 |
| Raw features | 1080 | 68.2 ± 3.5 | 90.5 ± 1.5 | 31.8 ± 3.5 |
| Proposed, labelled pairs | 1080 | 80.0 ± 3.5 | 95.3 ± 2.0 | 20.0 ± 3.5 |
| WCCN, labelled pairs | 1080 | 78.4 ± 3.5 | 94.5 ± 2.2 | 21.6 ± 3.5 |
| Self-calibration among distractors, proposed | 1080 | 78.0 ± 3.3 | 94.2 ± 1.4 | 22.1 ± 3.3 |
| Self-calibration among distractors, WCCN | 1080 | 67.9 ± 4.2 | 89.6 ± 1.9 | 32.0 ± 4.1 |
| Proposed, 3 images fused | 1080 | 94.0 ± 3.3 | 99.7 ± 0.2 | 6.0 ± 3.3 |
| WCCN, 3 images fused | 1080 | 92.7 ± 3.2 | 99.5 ± 0.5 | 7.3 ± 3.2 |
| Raw features | 3823 | 53.5 ± 3.4 | 80.8 ± 2.2 | 46.4 ± 3.4 |
| Proposed, labelled pairs | 3823 | 69.5 ± 3.1 | 89.4 ± 2.7 | 30.6 ± 3.1 |
| WCCN, labelled pairs | 3823 | 67.1 ± 2.8 | 88.5 ± 2.9 | 32.9 ± 2.8 |
| Self-calibration among distractors, proposed | 3823 | 67.2 ± 2.7 | 86.9 ± 2.0 | 32.9 ± 2.7 |
| Self-calibration among distractors, WCCN | 3823 | 54.7 ± 3.5 | 81.0 ± 2.4 | 45.3 ± 3.5 |
| Proposed, 3 images fused | 3823 | 87.9 ± 4.6 | 97.9 ± 1.2 | 12.1 ± 4.6 |
| WCCN, 3 images fused | 3823 | 85.6 ± 4.8 | 97.7 ± 1.4 | 14.4 ± 4.8 |

## C. XQLFW (fitted on SCface)

| Method | Accuracy | AUC | TAR@FAR=1% |
|---|---|---|---|
| Raw features | 92.73 ± 0.86 | 97.32 | 82.07 |
| Proposed | 92.20 ± 0.70 | 97.18 | 80.93 |
| WCCN (alpha 0.7) | 92.12 ± 0.65 | 97.16 | 81.07 |
