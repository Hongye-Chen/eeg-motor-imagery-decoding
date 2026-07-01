# BNCI2014_001 - CSP + LDA Cross-Session Stability Analysis

This document analyses the existing Step 7 CSP + LDA results. Step 7 already
used the protocol cross-session split: **train on `0train`, test on the
held-out `1test` session**. Nothing is retrained or tuned here - this
uses the train-CV vs held-out-test gap as a diagnostic proxy for
cross-session transfer.

## Metric

- **Held-out test accuracy / macro-F1**: cross-session performance (0train -> 1test).
- **Train CV accuracy**: 5-fold stratified accuracy on the training session only
  (within-session, leakage-free reference).
- **Generalization gap** = `train_cv_accuracy_mean - test_accuracy`.
  - gap > 0: held-out test is lower than the train-CV reference.
  - gap <= 0: held-out test is at least as high as the train-CV reference.

![Cross-session gap](cross_session_gap.png)

## Per-subject stability

| Subject | Test acc | Test macro-F1 | Train CV acc | Gap (CV - test) | Pattern |
| --- | --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.740 | 0.736 +/- 0.070 | -0.003 | small gap / stable transfer |
| 02 | 0.528 | 0.477 | 0.618 +/- 0.059 | +0.090 | small gap / stable transfer |
| 03 | 0.715 | 0.695 | 0.844 +/- 0.037 | +0.128 | session shift |
| 04 | 0.639 | 0.626 | 0.548 +/- 0.059 | -0.091 | small gap / stable transfer |
| 05 | 0.323 | 0.247 | 0.410 +/- 0.055 | +0.087 | weak separability |
| 06 | 0.486 | 0.476 | 0.503 +/- 0.026 | +0.017 | weak separability |
| 07 | 0.545 | 0.468 | 0.806 +/- 0.041 | +0.261 | session shift |
| 08 | 0.705 | 0.701 | 0.816 +/- 0.037 | +0.111 | moderate |
| 09 | 0.771 | 0.745 | 0.660 +/- 0.057 | -0.111 | small gap / stable transfer |
| **mean +/- std** | 0.606 +/- 0.147 | 0.575 +/- 0.169 | 0.660 +/- 0.153 | +0.054 +/- 0.116 | - |

## Highlights

- Strongest cross-session test: **subject 09** (acc 0.771).
- Weakest cross-session test: **subject 05** (acc 0.323).
- Largest positive gap (biggest cross-session drop): **subject 07** (gap +0.261).
- Most negative gap (test >= within-session CV): **subject 09** (gap -0.111).
- Mean generalization gap across subjects: +0.054 +/- 0.116.

## Patterns

Subjects are tagged with the transparent thresholds listed below; the raw
numbers in the table above always take precedence over the label.

### Session shift (high within-session CV, large positive gap)

- Subject 03: train CV 0.844 -> test 0.715 (gap +0.128).
- Subject 07: train CV 0.806 -> test 0.545 (gap +0.261).

These subjects learn the task well within a session but lose accuracy on the held-out session: the CSP filters / LDA boundary do not fully transfer across sessions (cross-session non-stationarity).

### Weak within-subject separability (low CV and low test)

- Subject 05: train CV 0.410 -> test 0.323 (gap +0.087).
- Subject 06: train CV 0.503 -> test 0.486 (gap +0.017).

Accuracy is low even within a session, so the single 8-32 Hz CSP+LDA setup does not separate these subjects' classes well; the low test score is not mainly a transfer problem. Kept and revisited in later error analysis.

### Small gap / stable transfer

- Subject 01: train CV 0.736 -> test 0.740 (gap -0.003).
- Subject 02: train CV 0.618 -> test 0.528 (gap +0.090).
- Subject 04: train CV 0.548 -> test 0.639 (gap -0.091).
- Subject 09: train CV 0.660 -> test 0.771 (gap -0.111).

These subjects show a small or negative gap between the training-session CV reference and the held-out test score. A negative gap means the held-out test score is higher than the train-CV reference, likely reflecting split variability or session-specific differences rather than a true improvement across sessions.

### Moderate (in-between)

- Subject 08: train CV 0.816 -> test 0.705 (gap +0.111).

Still-usable cross-session accuracy with a mild drop from the within-session CV.

## Tagging thresholds

- Weak separability: train CV < 0.55 and test < 0.50.
- Session shift: gap >= 0.12 and train CV >= 0.65.
- Small gap / stable transfer: gap <= 0.10.
- Moderate: none of the above.
- Precedence: weak separability -> session shift -> stable -> moderate.

## Notes

- Based entirely on the saved Step 7 CSP + LDA results; no retraining, no
  tuning, and no change to preprocessing, hyperparameters, subject list, or
  session split.
- All subjects are retained. Weak subjects (e.g. subject 05) are documented as
  part of motor-imagery BCI variability and revisited in later error analysis,
  not removed.
- This is an interpretation of the existing cross-session baseline, not a new
  model result.
- Machine-readable per-subject gaps: `cross_session_gaps.csv`.
