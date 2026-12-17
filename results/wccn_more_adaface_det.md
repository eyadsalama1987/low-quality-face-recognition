# WCCN beside the proposed projections (adaface_det)

Pseudo-label precision: all distances 100.0% (min 100.0%), 4.20 m only 99.8% (min 99.2%)

## A. SCface (mean ± 95% CI over 5 splits)

| Method | Probes | Rank-1 | EER | CFM |
|---|---|---|---|---|
| Raw features | 4.20 m | 87.9 ± 1.9 | 6.0 ± 0.5 | 6.6 ± 1.3 |
| Raw features | all | 95.7 ± 0.7 | 3.3 ± 0.4 | 1.7 ± 0.5 |
| Proposed, labelled pairs | 4.20 m | 90.3 ± 2.1 | 5.4 ± 1.2 | 4.0 ± 1.6 |
| Proposed, labelled pairs | all | 96.5 ± 0.7 | 2.6 ± 0.3 | 1.0 ± 0.3 |
| WCCN, labelled pairs | 4.20 m | 91.0 ± 1.7 | 5.2 ± 0.5 | 4.9 ± 1.2 |
| WCCN, labelled pairs | all | 96.7 ± 0.6 | 2.5 ± 0.4 | 1.2 ± 0.5 |
| Self-calibration, proposed | 4.20 m | 90.0 ± 1.3 | 5.7 ± 1.2 | 4.7 ± 1.8 |
| Self-calibration, proposed | all | 96.4 ± 0.5 | 2.6 ± 0.5 | 1.3 ± 0.6 |
| Self-calibration, WCCN | 4.20 m | 88.6 ± 1.8 | 5.8 ± 1.0 | 6.0 ± 2.1 |
| Self-calibration, WCCN | all | 95.9 ± 0.7 | 2.7 ± 0.3 | 1.8 ± 0.7 |
| Self-calibration (4.20 m pool), proposed | 4.20 m | 90.2 ± 1.8 | 5.4 ± 1.1 | 4.0 ± 1.5 |
| Self-calibration (4.20 m pool), proposed | all | 96.4 ± 0.7 | 2.6 ± 0.3 | 1.2 ± 0.4 |
| Self-calibration (4.20 m pool), WCCN | 4.20 m | 89.6 ± 1.9 | 5.1 ± 0.8 | 5.8 ± 1.6 |
| Self-calibration (4.20 m pool), WCCN | all | 96.2 ± 0.7 | 2.8 ± 0.3 | 1.2 ± 0.5 |

alpha selected per split (proposed / WCCN): 0.8/0.8; 0.7/0.7; 0.8/0.7; 0.8/0.7; 0.3/0.8

## C. XQLFW (fitted on SCface)

| Method | Accuracy | AUC | TAR@FAR=1% |
|---|---|---|---|
| Raw features | 92.73 ± 0.86 | 97.32 | 82.07 |
| Proposed | 92.33 ± 0.63 | 97.20 | 81.07 |
| WCCN (alpha 0.8) | 92.20 ± 0.79 | 97.15 | 82.00 |
