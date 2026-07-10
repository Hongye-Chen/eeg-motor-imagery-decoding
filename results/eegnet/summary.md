# BNCI2014_001 - EEGNet Baseline

- Model: EEGNet (F1=8, D=2, F2=16, kernel_length=64, drop_prob=0.25)
- Training: adamw lr=0.001, wd=0.0001, batch=64, <=500 epochs, early stop patience=75 on val_acc, val_fraction=0.2
- Input: per-channel z-score (train stats only) | Device: cuda
- Preprocessing: 22 EEG | 8.0-32.0 Hz | [2.0, 6.0] s | 4 classes
- Cross-session split: `0train -> 1test` | Seed: 42
- Label map (name -> code): `{'left_hand': 0, 'right_hand': 1, 'feet': 2, 'tongue': 3}`

![Subject-wise scores](subject_wise_scores.png)

| Subject | Test acc | Macro-F1 | Train acc (final) | Val acc (best) | Best epoch | Chance |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | 0.722 | 0.719 | 0.996 | 0.828 | 198 | 0.25 |
| 02 | 0.420 | 0.421 | 0.974 | 0.638 | 159 | 0.25 |
| 03 | 0.868 | 0.863 | 0.996 | 0.966 | 165 | 0.25 |
| 04 | 0.465 | 0.460 | 0.991 | 0.586 | 297 | 0.25 |
| 05 | 0.288 | 0.268 | 0.939 | 0.397 | 191 | 0.25 |
| 06 | 0.455 | 0.450 | 0.974 | 0.603 | 199 | 0.25 |
| 07 | 0.236 | 0.181 | 0.952 | 0.328 | 1 | 0.25 |
| 08 | 0.698 | 0.696 | 1.000 | 0.879 | 197 | 0.25 |
| 09 | 0.774 | 0.776 | 1.000 | 0.879 | 169 | 0.25 |
| **mean +/- std** | 0.547 +/- 0.224 | 0.537 +/- 0.237 | | | | |

## Comparison vs CSP + LDA

![Model comparison](comparison_vs_csp_lda.png)

| Subject | CSP+LDA acc | EEGNet acc | d(acc) | CSP+LDA F1 | EEGNet F1 | d(F1) |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.722 | -0.017 | 0.740 | 0.719 | -0.021 |
| 02 | 0.528 | 0.420 | -0.108 | 0.477 | 0.421 | -0.056 |
| 03 | 0.715 | 0.868 | +0.153 | 0.695 | 0.863 | +0.168 |
| 04 | 0.639 | 0.465 | -0.174 | 0.626 | 0.460 | -0.166 |
| 05 | 0.323 | 0.288 | -0.035 | 0.247 | 0.268 | +0.021 |
| 06 | 0.486 | 0.455 | -0.031 | 0.476 | 0.450 | -0.026 |
| 07 | 0.545 | 0.236 | -0.309 | 0.468 | 0.181 | -0.287 |
| 08 | 0.705 | 0.698 | -0.007 | 0.701 | 0.696 | -0.005 |
| 09 | 0.771 | 0.774 | +0.003 | 0.745 | 0.776 | +0.031 |
| **mean** | 0.606 | 0.547 | -0.058 | 0.575 | 0.537 | -0.038 |

- EEGNet mean test accuracy 0.547 vs CSP + LDA 0.606 (delta -0.058); EEGNet wins on 2/9 subjects.
- 'd(acc)'/'d(F1)' are EEGNet minus CSP + LDA; positive means EEGNet is better.
- Machine-readable comparison: `comparison_vs_csp_lda.csv`.

## Per-subject training curves and confusion matrices

### Subject 01

![Subject 01 training curve](subject_01/training_curve.png)

![Subject 01 confusion matrix](subject_01/confusion_matrix.png)

### Subject 02

![Subject 02 training curve](subject_02/training_curve.png)

![Subject 02 confusion matrix](subject_02/confusion_matrix.png)

### Subject 03

![Subject 03 training curve](subject_03/training_curve.png)

![Subject 03 confusion matrix](subject_03/confusion_matrix.png)

### Subject 04

![Subject 04 training curve](subject_04/training_curve.png)

![Subject 04 confusion matrix](subject_04/confusion_matrix.png)

### Subject 05

![Subject 05 training curve](subject_05/training_curve.png)

![Subject 05 confusion matrix](subject_05/confusion_matrix.png)

### Subject 06

![Subject 06 training curve](subject_06/training_curve.png)

![Subject 06 confusion matrix](subject_06/confusion_matrix.png)

### Subject 07

![Subject 07 training curve](subject_07/training_curve.png)

![Subject 07 confusion matrix](subject_07/confusion_matrix.png)

### Subject 08

![Subject 08 training curve](subject_08/training_curve.png)

![Subject 08 confusion matrix](subject_08/confusion_matrix.png)

### Subject 09

![Subject 09 training curve](subject_09/training_curve.png)

![Subject 09 confusion matrix](subject_09/confusion_matrix.png)

## Notes

- Same preprocessing, split, seed, and metrics as the CSP + LDA baseline, so the two are directly comparable.
- 'Train acc (final)' is the end-of-training training accuracy (how much the model memorised the training
  session); 'Val acc (best)' is the peak validation accuracy at the early-stopping epoch. A large
  Train(final) - Val(best) gap indicates overfitting. Full per-epoch curves are in `subject_XX/training_log.csv`.
- EEGNet inputs are per-channel z-scored using training-session statistics only; the validation split and
  early stopping use the training session only - the `1test` session is untouched during training.
- EEGNet is not required to beat CSP + LDA; results are preserved as-is. Likely drivers of any gap:
  small per-subject data (288 training trials), hyper-parameter sensitivity, and cross-session shift.
- Per-epoch curves live in each `subject_XX/training_log.csv`; full metrics in `subject_XX/metrics.json`.
- Model-ready arrays and raw EEG are not committed; regenerate them with the workflow.
