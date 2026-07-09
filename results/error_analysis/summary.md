# BNCI2014_001 - Error Analysis (Step 11)

Evidence-based analysis built only from saved predictions, metrics, and
confusion matrices (CSP + LDA Step 7, EEGNet Step 9) plus the Step 8
cross-session gaps. No retraining, no tuning, no protocol change, and no
subject removed. This is a result artifact for later review, not final
report wording.

- Sources: `results/csp_lda/`, `results/eegnet/`, `results/csp_lda/cross_session_analysis.json`.
- Subjects analysed: 9; classes (code order): left_hand, right_hand, feet, tongue; chance = 0.25.

## Subject difficulty ranking

Ranked by held-out test accuracy (`0train -> 1test`). `d(acc)` is EEGNet minus
CSP + LDA; `CSP CV gap (Step 8)` is the Step 8 within-session-CV minus held-out-test
gap for CSP + LDA (positive = drop on the held-out session).

| Subject | CSP acc | EEGNet acc | d(acc) | CSP CV gap (Step 8) | Step 8 pattern |
| --- | --- | --- | --- | --- | --- |
| 01 | 0.740 | 0.722 | -0.017 | -0.003 | small gap / stable transfer |
| 02 | 0.528 | 0.420 | -0.108 | +0.090 | small gap / stable transfer |
| 03 | 0.715 | 0.868 | +0.153 | +0.128 | session shift |
| 04 | 0.639 | 0.465 | -0.174 | -0.091 | small gap / stable transfer |
| 05 | 0.323 | 0.288 | -0.035 | +0.087 | weak separability |
| 06 | 0.486 | 0.455 | -0.031 | +0.017 | weak separability |
| 07 | 0.545 | 0.236 | -0.309 | +0.261 | session shift |
| 08 | 0.705 | 0.698 | -0.007 | +0.111 | moderate |
| 09 | 0.771 | 0.774 | +0.003 | -0.111 | small gap / stable transfer |

- CSP + LDA: best S09 (0.771), worst S05 (0.323).
- EEGNet: best S03 (0.868), worst S07 (0.236).
- Hardest for both models: S05 (near chance under both). Strongest subjects by model: S09 for CSP + LDA and S03 for EEGNet.

## Class confusion patterns (pooled over subjects)

Confusion matrices summed across subjects (rows = true, columns = predicted).

![Pooled confusion - CSP + LDA](pooled_confusion_csp_lda.png)

![Pooled confusion - EEGNet](pooled_confusion_eegnet.png)

- CSP + LDA most-confused pair: feet <-> tongue (302 trials, both directions).
- EEGNet most-confused pair: feet <-> tongue (257 trials, both directions).
- Errors concentrate on the hand pair (left vs right) and the feet/tongue pair
  for both models. This is reported as the observed confusion structure, not a
  biological claim.

## Per-class performance: CSP + LDA vs EEGNet

![Per-class F1](perclass_f1_comparison.png)

| Class | CSP mean F1 | EEGNet mean F1 | delta |
| --- | --- | --- | --- |
| left_hand | 0.500 | 0.606 | +0.106 |
| right_hand | 0.606 | 0.519 | -0.087 |
| feet | 0.594 | 0.514 | -0.080 |
| tongue | 0.601 | 0.510 | -0.091 |

## Do the models fail the same way?

![Subject-wise accuracy difference](subject_accuracy_diff.png)

Trial-level agreement pooled over all 2592 test trials:

- Predictions agree on 47.6% of trials.
- Both correct: 38.2%; both wrong: 22.9%.
- Only CSP + LDA correct: 22.4%; only EEGNet correct: 16.6%.

The shared both-wrong mass marks trials/subjects that are hard for both
models under this protocol, while the asymmetric only-correct split shows
model-specific errors (see the S7 case study below). Per-subject detail is in
`model_agreement.csv`.

## Focused case study: Subject 7 (EEGNet-specific failure)

S7 is the clearest model-specific failure. CSP + LDA reaches 0.545 accuracy (macro-F1 0.468), but EEGNet
collapses to 0.236 (macro-F1 0.181), near the 0.25 chance level.

![S7 confusion: CSP + LDA vs EEGNet](s7_confusion_side_by_side.png)

![S7 EEGNet training curve](s7_eegnet_training_curve.png)

Observed evidence (no biological overclaim):

- EEGNet's S7 predictions collapse onto a subset of classes; near-zero per-class F1 for right_hand, tongue means those classes are almost never recovered.
- Training curve: train accuracy reaches 0.952 while the best validation accuracy is only 0.328 at epoch 1 (of 76 run), and validation accuracy then declines - the model overfits the training session with no
  held-out gain.
- Step 8 context: S7 has the largest CSP cross-session gap (+0.261, tagged "session shift"). CSP + LDA also drops across sessions here but still generalises (0.545); EEGNet does not show reliable held-out transfer in this run.

Why S7 stays in the benchmark as-is:

- The failure is specific to EEGNet under the same fixed protocol (identical split,
  seed, and preprocessing as every other subject). Retuning or removing S7 would
  bias the comparison, so it is kept and documented as an honest small-data
  cross-session deep-learning failure mode - not evidence about the person.

## Takeaways

- Large between-subject variability dominates; both models share the hardest
  subject (S05).
- The clearest EEGNet-specific failure is S7, which also has the largest Step 8
  CSP cross-session gap; other model differences should be interpreted subject by subject.
- Class errors concentrate on left/right hand and feet/tongue for both models.

## Notes

- Analysis-only: reads saved predictions/metrics; no retraining, tuning, subject
  removal, or edits to existing result files. Outputs live under
  `results/error_analysis/`.
- Machine-readable rollup: `error_analysis.json`; tables: `subject_ranking.csv`,
  `perclass_f1_by_model.csv`, `confusion_pooled_*.csv`, `model_agreement.csv`.
