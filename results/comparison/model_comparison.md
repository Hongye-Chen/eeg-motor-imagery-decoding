# Model comparison: CSP + LDA, Tangent space and EEGNet

## Inputs and protocol

| Item | Value |
|---|---|
| CSP + LDA results | `results/csp_lda` |
| Tangent space results | `results/tangent_space` |
| EEGNet results | `results/eegnet` |
| EEGNet seeds | 42, 43, 44 |
| Dataset | BNCI2014_001 |
| Train / test session | 0train / 1test |
| Band-pass | 8.0-32.0 Hz |
| Window | 2.0-6.0 s |
| Sampling rate | 250 Hz |
| Preprocessing blocks equal | yes |
| Subjects (CSP + LDA / Tangent space / EEGNet) | 9 / 9 / 9 |
| Protocol check | passed |

## Per subject

EEGNet: mean ± std over seeds (ddof 1).

| Subject | CSP + LDA accuracy | Tangent space accuracy | EEGNet accuracy | CSP + LDA macro-F1 | Tangent space macro-F1 | EEGNet macro-F1 |
|---|---|---|---|---|---|---|
| 01 | 0.740 | 0.816 | 0.661 ± 0.037 | 0.740 | 0.817 | 0.656 ± 0.036 |
| 02 | 0.528 | 0.562 | 0.292 ± 0.014 | 0.477 | 0.533 | 0.267 ± 0.011 |
| 03 | 0.715 | 0.823 | 0.831 ± 0.005 | 0.695 | 0.817 | 0.827 ± 0.011 |
| 04 | 0.639 | 0.642 | 0.435 ± 0.030 | 0.626 | 0.634 | 0.425 ± 0.033 |
| 05 | 0.323 | 0.490 | 0.323 ± 0.094 | 0.247 | 0.487 | 0.313 ± 0.084 |
| 06 | 0.486 | 0.559 | 0.392 ± 0.022 | 0.476 | 0.553 | 0.389 ± 0.022 |
| 07 | 0.545 | 0.684 | 0.534 ± 0.081 | 0.468 | 0.649 | 0.529 ± 0.082 |
| 08 | 0.705 | 0.688 | 0.707 ± 0.017 | 0.701 | 0.687 | 0.704 ± 0.017 |
| 09 | 0.771 | 0.764 | 0.738 ± 0.039 | 0.745 | 0.767 | 0.734 ± 0.040 |

Differences per subject (first model - second model).

| Subject | Accuracy: Tangent space - CSP + LDA | Accuracy: Tangent space - EEGNet | Accuracy: EEGNet - CSP + LDA | Macro-F1: Tangent space - CSP + LDA | Macro-F1: Tangent space - EEGNet | Macro-F1: EEGNet - CSP + LDA |
|---|---|---|---|---|---|---|
| 01 | +0.076 | +0.155 | -0.079 | +0.076 | +0.161 | -0.084 |
| 02 | +0.035 | +0.271 | -0.236 | +0.056 | +0.267 | -0.210 |
| 03 | +0.108 | -0.008 | +0.116 | +0.122 | -0.010 | +0.131 |
| 04 | +0.003 | +0.207 | -0.204 | +0.008 | +0.208 | -0.201 |
| 05 | +0.167 | +0.167 | +0.000 | +0.240 | +0.175 | +0.065 |
| 06 | +0.073 | +0.167 | -0.094 | +0.077 | +0.164 | -0.086 |
| 07 | +0.139 | +0.150 | -0.012 | +0.181 | +0.120 | +0.061 |
| 08 | -0.017 | -0.020 | +0.002 | -0.015 | -0.017 | +0.002 |
| 09 | -0.007 | +0.025 | -0.032 | +0.022 | +0.033 | -0.012 |

## Across subjects

Mean ± std over 9 subjects (ddof 1).

| Metric | CSP + LDA | Tangent space | EEGNet |
|---|---|---|---|
| Accuracy | 0.606 ± 0.147 | 0.670 ± 0.118 | 0.546 ± 0.196 |
| Macro-F1 | 0.575 ± 0.169 | 0.660 ± 0.122 | 0.538 ± 0.201 |

| EEGNet seed | Mean accuracy over subjects |
|---|---|
| 42 | 0.545 |
| 43 | 0.536 |
| 44 | 0.557 |

## Pairwise tests

| Item | Value |
|---|---|
| Test | Wilcoxon signed-rank, two-sided, exact |
| Data | per-subject test accuracy (EEGNet: mean over seeds) |
| Zero differences | dropped (zero method wilcox; tie: difference within 1e-09) |
| Correction | Holm, over 3 tests |
| SciPy | 1.17.1 |

| Pair (first vs second) | Mean accuracy difference (first - second) | First higher | Tied | First lower | Statistic | Non-zero pairs | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| Tangent space vs CSP + LDA | +0.064 | 7 | 0 | 2 | 5.000 | 9 | 0.0391 | 0.0781 |
| Tangent space vs EEGNet | +0.124 | 7 | 0 | 2 | 3.000 | 9 | 0.0195 | 0.0586 |
| EEGNet vs CSP + LDA | -0.060 | 2 | 1 | 6 | 7.000 | 8 | 0.148 | 0.148 |

## Per-class F1

Mean over subjects; EEGNet averaged over seeds first.

| Class | CSP + LDA | Tangent space | EEGNet |
|---|---|---|---|
| left_hand | 0.500 | 0.613 | 0.575 |
| right_hand | 0.606 | 0.667 | 0.580 |
| feet | 0.594 | 0.668 | 0.452 |
| tongue | 0.601 | 0.694 | 0.544 |

## Figures

![Test accuracy per subject](accuracy_comparison.png)

![Pooled confusion matrices](confusion_comparison.png)
