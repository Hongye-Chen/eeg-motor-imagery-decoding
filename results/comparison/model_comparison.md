# Model comparison: CSP + LDA and EEGNet

## Inputs and protocol

| Item | Value |
|---|---|
| CSP + LDA results | `results/csp_lda` |
| EEGNet results | `results/eegnet` |
| EEGNet seeds | 42, 43, 44 |
| Dataset | BNCI2014_001 |
| Train / test session | 0train / 1test |
| Band-pass | 8.0-32.0 Hz |
| Window | 2.0-6.0 s |
| Sampling rate | 250 Hz |
| Preprocessing blocks equal | yes |
| Subjects (CSP + LDA / EEGNet) | 9 / 9 |
| Protocol check | passed |

## Per subject

EEGNet: mean ± std over seeds (ddof 1). Differences: EEGNet - CSP + LDA.

| Subject | CSP + LDA accuracy | EEGNet accuracy | Accuracy difference | CSP + LDA macro-F1 | EEGNet macro-F1 | Macro-F1 difference |
|---|---|---|---|---|---|---|
| 01 | 0.740 | 0.661 ± 0.037 | -0.079 | 0.740 | 0.656 ± 0.036 | -0.084 |
| 02 | 0.528 | 0.292 ± 0.014 | -0.236 | 0.477 | 0.267 ± 0.011 | -0.210 |
| 03 | 0.715 | 0.831 ± 0.005 | +0.116 | 0.695 | 0.827 ± 0.011 | +0.131 |
| 04 | 0.639 | 0.435 ± 0.030 | -0.204 | 0.626 | 0.425 ± 0.033 | -0.201 |
| 05 | 0.323 | 0.323 ± 0.094 | +0.000 | 0.247 | 0.313 ± 0.084 | +0.065 |
| 06 | 0.486 | 0.392 ± 0.022 | -0.094 | 0.476 | 0.389 ± 0.022 | -0.086 |
| 07 | 0.545 | 0.534 ± 0.081 | -0.012 | 0.468 | 0.529 ± 0.082 | +0.061 |
| 08 | 0.705 | 0.707 ± 0.017 | +0.002 | 0.701 | 0.704 ± 0.017 | +0.002 |
| 09 | 0.771 | 0.738 ± 0.039 | -0.032 | 0.745 | 0.734 ± 0.040 | -0.012 |

## Across subjects

Mean ± std over 9 subjects (ddof 1).

| Metric | CSP + LDA | EEGNet | Mean difference (EEGNet - CSP + LDA) |
|---|---|---|---|
| Accuracy | 0.606 ± 0.147 | 0.546 ± 0.196 | -0.060 |
| Macro-F1 | 0.575 ± 0.169 | 0.538 ± 0.201 | -0.037 |

| Subjects by accuracy (tie: difference within 1e-09) | Count |
|---|---|
| EEGNet higher | 2 |
| CSP + LDA higher | 6 |
| Tied | 1 |

| EEGNet seed | Mean accuracy over subjects |
|---|---|
| 42 | 0.545 |
| 43 | 0.536 |
| 44 | 0.557 |

## Test

| Item | Value |
|---|---|
| Test | Wilcoxon signed-rank, two-sided |
| Pairs | per-subject test accuracy (EEGNet seed mean, CSP+LDA) |
| n | 9 |
| Statistic | 7.000 |
| p-value | 0.148 |
| Method | permutation (all sign assignments) |
| Zero method | wilcox |
| Zero differences | 1 |
| Tied absolute differences | no |
| SciPy | 1.17.1 |

## Per-class F1

Mean over subjects; EEGNet averaged over seeds first.

| Class | CSP + LDA | EEGNet |
|---|---|---|
| left_hand | 0.500 | 0.575 |
| right_hand | 0.606 | 0.580 |
| feet | 0.594 | 0.452 |
| tongue | 0.601 | 0.544 |

## Figures

![Test accuracy per subject](accuracy_comparison.png)

![Pooled confusion matrices](confusion_comparison.png)
