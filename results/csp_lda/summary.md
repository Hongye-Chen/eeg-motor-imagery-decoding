# BNCI2014_001 - CSP + LDA Baseline

- Model: CSP+LDA (CSP n_components=8, reg=None, LDA solver=svd)
- Preprocessing: 22 EEG | 8.0-32.0 Hz | [2.0, 6.0] s | 4 classes
- Cross-session split: `0train -> 1test` | Seed: 42
- Label map (name -> code): `{'left_hand': 0, 'right_hand': 1, 'feet': 2, 'tongue': 3}`

| Subject | Test acc | Macro-F1 | Train CV acc (5-fold) | Chance |
| --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.740 | 0.736 +/- 0.070 | 0.25 |

## Per-subject confusion matrices

### Subject 01

![Subject 01 confusion matrix](subject_01/confusion_matrix.png)

## Notes

- CSP is fit on the training session only and applied to the held-out test session;
  LDA is fit on training features only - no test data informs any fitted transform.
- 'Train CV acc' is a 5-fold stratified accuracy on the training session only (diagnostic).
- Per-trial predictions and full metrics live in each `subject_XX/`.
- Model-ready arrays and raw EEG are not committed; regenerate them with the workflow.
