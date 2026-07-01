# BNCI2014_001 - CSP + LDA Baseline

- Model: CSP+LDA (CSP n_components=8, reg=None, LDA solver=svd)
- Preprocessing: 22 EEG | 8.0-32.0 Hz | [2.0, 6.0] s | 4 classes
- Cross-session split: `0train -> 1test` | Seed: 42
- Label map (name -> code): `{'left_hand': 0, 'right_hand': 1, 'feet': 2, 'tongue': 3}`

![Subject-wise scores](subject_wise_scores.png)

| Subject | Test acc | Macro-F1 | Train CV acc (5-fold) | Chance |
| --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.740 | 0.736 +/- 0.070 | 0.25 |
| 02 | 0.528 | 0.477 | 0.618 +/- 0.059 | 0.25 |
| 03 | 0.715 | 0.695 | 0.844 +/- 0.037 | 0.25 |
| 04 | 0.639 | 0.626 | 0.548 +/- 0.059 | 0.25 |
| 05 | 0.323 | 0.247 | 0.410 +/- 0.055 | 0.25 |
| 06 | 0.486 | 0.476 | 0.503 +/- 0.026 | 0.25 |
| 07 | 0.545 | 0.468 | 0.806 +/- 0.041 | 0.25 |
| 08 | 0.705 | 0.701 | 0.816 +/- 0.037 | 0.25 |
| 09 | 0.771 | 0.745 | 0.660 +/- 0.057 | 0.25 |
| **mean +/- std** | 0.606 +/- 0.147 | 0.575 +/- 0.169 | | |

## Per-subject confusion matrices

### Subject 01

![Subject 01 confusion matrix](subject_01/confusion_matrix.png)

### Subject 02

![Subject 02 confusion matrix](subject_02/confusion_matrix.png)

### Subject 03

![Subject 03 confusion matrix](subject_03/confusion_matrix.png)

### Subject 04

![Subject 04 confusion matrix](subject_04/confusion_matrix.png)

### Subject 05

![Subject 05 confusion matrix](subject_05/confusion_matrix.png)

### Subject 06

![Subject 06 confusion matrix](subject_06/confusion_matrix.png)

### Subject 07

![Subject 07 confusion matrix](subject_07/confusion_matrix.png)

### Subject 08

![Subject 08 confusion matrix](subject_08/confusion_matrix.png)

### Subject 09

![Subject 09 confusion matrix](subject_09/confusion_matrix.png)

## Notes

- CSP is fit on the training session only and applied to the held-out test session;
  LDA is fit on training features only - no test data informs any fitted transform.
- 'Train CV acc' is a 5-fold stratified accuracy on the training session only (diagnostic).
- Per-trial predictions and full metrics live in each `subject_XX/`.
- Machine-readable per-subject scores: `subject_scores.csv`.
- Model-ready arrays and raw EEG are not committed; regenerate them with the workflow.
