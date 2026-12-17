# WCCN beside the proposed projections (buffalo_l)

Pseudo-label precision: all distances 100.0% (min 100.0%), 4.20 m only 100.0% (min 100.0%), among distractors 100.0% (min 100.0%)

## A. SCface (mean ± 95% CI over 5 splits)

| Method | Probes | Rank-1 | EER | CFM |
|---|---|---|---|---|
| Raw features | 4.20 m | 91.1 ± 2.9 | 3.6 ± 0.5 | 5.6 ± 1.5 |
| Raw features | all | 97.0 ± 1.0 | 2.2 ± 0.3 | 1.6 ± 0.6 |
| Proposed, labelled pairs | 4.20 m | 95.6 ± 0.5 | 2.2 ± 0.4 | 3.1 ± 0.7 |
| Proposed, labelled pairs | all | 98.5 ± 0.2 | 1.5 ± 0.2 | 0.8 ± 0.2 |
| WCCN, labelled pairs | 4.20 m | 95.9 ± 1.2 | 2.4 ± 0.4 | 2.6 ± 1.2 |
| WCCN, labelled pairs | all | 98.6 ± 0.4 | 1.6 ± 0.3 | 0.7 ± 0.4 |
| Self-calibration, proposed | 4.20 m | 95.1 ± 0.9 | 2.3 ± 0.6 | 3.2 ± 0.7 |
| Self-calibration, proposed | all | 98.4 ± 0.3 | 1.5 ± 0.3 | 0.9 ± 0.2 |
| Self-calibration, WCCN | 4.20 m | 93.9 ± 1.5 | 2.6 ± 0.7 | 4.0 ± 1.2 |
| Self-calibration, WCCN | all | 98.0 ± 0.5 | 1.6 ± 0.4 | 1.2 ± 0.4 |
| Self-calibration (4.20 m pool), proposed | 4.20 m | 94.5 ± 1.4 | 2.8 ± 0.6 | 3.7 ± 0.7 |
| Self-calibration (4.20 m pool), proposed | all | 98.1 ± 0.6 | 1.7 ± 0.3 | 1.1 ± 0.4 |
| Self-calibration (4.20 m pool), WCCN | 4.20 m | 94.2 ± 1.4 | 2.8 ± 0.8 | 3.4 ± 0.4 |
| Self-calibration (4.20 m pool), WCCN | all | 97.9 ± 0.6 | 1.9 ± 0.4 | 1.0 ± 0.2 |

alpha selected per split (proposed / WCCN): 0.7/0.7; 0.5/0.7; 0.7/0.9; 0.8/0.8; 0.8/0.7

## B. SCface 4.20 m with distractors

| Method | Gallery | Rank-1 | Rank-10 | CFM |
|---|---|---|---|---|
| Raw features | 80 | 91.1 ± 2.9 | 99.2 ± 0.5 | 5.6 ± 1.5 |
| Proposed, labelled pairs | 80 | 95.6 ± 0.5 | 99.6 ± 0.3 | 3.1 ± 0.7 |
| WCCN, labelled pairs | 80 | 95.9 ± 1.2 | 99.7 ± 0.3 | 2.6 ± 1.2 |
| Self-calibration among distractors, proposed | 80 | 95.0 ± 1.2 | 99.6 ± 0.2 | 3.5 ± 0.7 |
| Self-calibration among distractors, WCCN | 80 | 94.0 ± 2.2 | 99.3 ± 0.3 | 4.0 ± 1.4 |
| Proposed, 3 images fused | 80 | 99.9 ± 0.1 | 100.0 ± 0.0 | 0.1 ± 0.1 |
| WCCN, 3 images fused | 80 | 99.9 ± 0.2 | 100.0 ± 0.0 | 0.1 ± 0.2 |
| Raw features | 1080 | 68.0 ± 2.9 | 90.9 ± 2.3 | 32.0 ± 2.9 |
| Proposed, labelled pairs | 1080 | 76.9 ± 3.1 | 94.5 ± 1.9 | 23.1 ± 3.1 |
| WCCN, labelled pairs | 1080 | 75.8 ± 2.7 | 94.2 ± 2.5 | 23.9 ± 2.7 |
| Self-calibration among distractors, proposed | 1080 | 75.3 ± 2.6 | 94.1 ± 1.4 | 24.6 ± 2.5 |
| Self-calibration among distractors, WCCN | 1080 | 67.3 ± 3.4 | 90.2 ± 2.8 | 32.4 ± 3.4 |
| Proposed, 3 images fused | 1080 | 94.2 ± 2.3 | 99.1 ± 0.9 | 5.8 ± 2.4 |
| WCCN, 3 images fused | 1080 | 93.2 ± 3.0 | 99.1 ± 1.2 | 6.6 ± 2.9 |
| Raw features | 3823 | 51.7 ± 2.5 | 80.7 ± 3.2 | 48.4 ± 2.5 |
| Proposed, labelled pairs | 3823 | 65.8 ± 3.1 | 88.4 ± 2.6 | 34.2 ± 3.1 |
| WCCN, labelled pairs | 3823 | 63.0 ± 3.6 | 87.6 ± 3.4 | 37.0 ± 3.6 |
| Self-calibration among distractors, proposed | 3823 | 62.4 ± 3.0 | 87.0 ± 3.0 | 37.6 ± 3.0 |
| Self-calibration among distractors, WCCN | 3823 | 53.1 ± 3.3 | 80.2 ± 2.5 | 46.9 ± 3.3 |
| Proposed, 3 images fused | 3823 | 87.3 ± 4.0 | 97.8 ± 1.7 | 12.7 ± 4.0 |
| WCCN, 3 images fused | 3823 | 84.5 ± 4.4 | 97.4 ± 2.1 | 15.4 ± 4.4 |

## C. XQLFW (fitted on SCface)

| Method | Accuracy | AUC | TAR@FAR=1% |
|---|---|---|---|
| Raw features | 91.53 ± 0.71 | 97.11 | 79.73 |
| Proposed | 91.82 ± 0.79 | 97.02 | 79.87 |
| WCCN (alpha 0.7) | 91.72 ± 0.64 | 96.92 | 79.80 |
