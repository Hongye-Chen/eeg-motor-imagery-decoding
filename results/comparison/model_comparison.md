# BNCI2014_001 - Model Comparison: CSP + LDA vs EEGNet (Step 10)

Consolidated from the saved per-model results (no retraining, no tuning, and
no change to preprocessing, subjects, split, or seed). CSP + LDA is the Step 7
classical baseline; EEGNet is the Step 9 deep-learning model. Both were
evaluated subject-wise on the same `0train -> 1test` cross-session split.

## Protocol verification

All 18 protocol checks passed (18/18); the two models are
directly comparable: same subjects, same cross-session split, identical
22-EEG / 8-32 Hz / [2.0, 6.0] s preprocessing and label map, and the same
random seed. Comparison therefore reflects the models, not the setup.

Recomputed deltas match EEGNet's already-saved `comparison` block, so the
existing comparison artifacts are confirmed rather than replaced.

## Headline

- CSP + LDA: mean test accuracy **0.606 +/- 0.147**, macro-F1 0.575 +/- 0.169.
- EEGNet:    mean test accuracy **0.547 +/- 0.224**, macro-F1 0.537 +/- 0.237.
- On average **CSP+LDA** is higher: mean EEGNet-CSP = -0.058 accuracy, -0.038 macro-F1 (margins 0.058 / 0.038).
- EEGNet wins **2/9** subjects by accuracy (S03, S09); CSP + LDA wins 7/9 (S01, S02, S04, S05, S06, S07, S08).
- Near-ties (|delta accuracy| <= 0.02): S01, S08, S09.
- Chance level: 0.25.

![Accuracy comparison](accuracy_comparison.png)

![Macro-F1 comparison](macro_f1_comparison.png)

## Per-subject

| Subject | CSP acc | EEGNet acc | d(acc) | CSP F1 | EEGNet F1 | d(F1) | Better (acc) | CSP session pattern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.722 | -0.017 | 0.740 | 0.719 | -0.021 | CSP+LDA | small gap / stable transfer |
| 02 | 0.528 | 0.420 | -0.108 | 0.477 | 0.421 | -0.056 | CSP+LDA | small gap / stable transfer |
| 03 | 0.715 | 0.868 | +0.153 | 0.695 | 0.863 | +0.168 | EEGNet | session shift |
| 04 | 0.639 | 0.465 | -0.174 | 0.626 | 0.460 | -0.166 | CSP+LDA | small gap / stable transfer |
| 05 | 0.323 | 0.288 | -0.035 | 0.247 | 0.268 | +0.021 | CSP+LDA | weak separability |
| 06 | 0.486 | 0.455 | -0.031 | 0.476 | 0.450 | -0.026 | CSP+LDA | weak separability |
| 07 | 0.545 | 0.236 | -0.309 | 0.468 | 0.181 | -0.287 | CSP+LDA | session shift |
| 08 | 0.705 | 0.698 | -0.007 | 0.701 | 0.696 | -0.005 | CSP+LDA | moderate |
| 09 | 0.771 | 0.774 | +0.003 | 0.745 | 0.776 | +0.031 | EEGNet | small gap / stable transfer |
| **mean +/- std** | 0.606 +/- 0.147 | 0.547 +/- 0.224 | -0.058 | 0.575 +/- 0.169 | 0.537 +/- 0.237 | -0.038 | | |

- `d(acc)` / `d(F1)` are EEGNet minus CSP + LDA; positive means EEGNet is better.

## Interpretation

- Both models show the large between-subject variability that is characteristic
  of motor-imagery BCI; neither is uniformly best.
- EEGNet clearly wins only S03 (+0.153 accuracy) and is a virtual
  tie on S09 (+0.003); it is competitive (near-tie) on S01 and S08.
- Two subjects fall near chance for different reasons: S05 is hard for **both**
  models (weak class separability), whereas S07 is an **EEGNet-specific** failure
  (delta -0.309 accuracy) - EEGNet overfits the training session and
  does not transfer, while CSP + LDA still generalises on that subject.
- On this small, cross-session 2a setup (~230 training trials/subject) the classical
  CSP + LDA baseline remains the stronger overall model; the EEGNet gap is reported
  as-is rather than tuned away.

## Notes

- Analysis-only: reads saved per-model summaries; does not retrain, tune, drop
  subjects, or edit any raw result file.
- Sources: `results/csp_lda/summary.json`, `results/eegnet/summary.json`, `results/csp_lda/cross_session_analysis.json`.
- Machine-readable per-subject table: `model_comparison.csv`; full aggregate: `model_comparison.json`.
- Each model's own per-subject metrics are the source of truth; deltas were
  cross-checked against EEGNet's saved comparison block.
