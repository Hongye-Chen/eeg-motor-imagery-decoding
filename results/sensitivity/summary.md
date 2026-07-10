# BNCI2014_001 - CSP + LDA Sensitivity Analysis (Step 12A, optional)

Optional signal-processing sensitivity check. It reuses the exact Step 7
CSP + LDA setup (n_components=8, reg=None, seed 42), the same subjects, the
same `0train -> 1test` cross-session split, and the same metrics, changing
**one factor at a time**. It does **not** replace or tune the main
CSP + LDA / EEGNet benchmark, and it includes no EEGNet, multi-seed, or
per-subject rescue experiments.

- Subjects: 9 | classes: 4 | chance: 0.25 | std across subjects (ddof=1).
- Reference condition (full 0-4 s window, 8-32 Hz) mean accuracy: 0.606.
- Consistency check: Step 7 baseline mean accuracy was 0.606 (difference +0.000); the reference reproduces the main baseline.

## Sweep A - time window (band fixed at 8-32 Hz)

Window seconds are relative to the cue; absolute seconds are within the trial.

![Time-window comparison](time_window_comparison.png)

| Condition | After cue (s) | Absolute (s) | Samples | Accuracy | Macro-F1 | d(acc) vs ref | Subjects improved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full_0.0_4.0 (ref) | 0.0-4.0 | 2.0-6.0 | 1001 | 0.606 +/- 0.147 | 0.575 +/- 0.169 | +0.000 | - |
| w_0.5_2.5 | 0.5-2.5 | 2.5-4.5 | 501 | 0.629 +/- 0.174 | 0.611 +/- 0.188 | +0.023 | 6/9 |
| w_0.5_4.0 | 0.5-4.0 | 2.5-6.0 | 876 | 0.638 +/- 0.154 | 0.614 +/- 0.171 | +0.032 | 8/9 |
| w_1.0_4.0 | 1.0-4.0 | 3.0-6.0 | 751 | 0.615 +/- 0.167 | 0.587 +/- 0.195 | +0.009 | 5/9 |

- Best mean accuracy: **w_0.5_4.0** (0.638), +0.032 vs the full-window reference - a modest change.

## Sweep B - frequency band (window fixed at full 0-4 s)

![Frequency-band comparison](frequency_band_comparison.png)

| Condition | Band (Hz) | Accuracy | Macro-F1 | d(acc) vs ref | Subjects improved |
| --- | --- | --- | --- | --- | --- |
| band_8_32 (ref) | 8-32 | 0.606 +/- 0.147 | 0.575 +/- 0.169 | +0.000 | - |
| mu_8_12 | 8-12 | 0.517 +/- 0.165 | 0.484 +/- 0.181 | -0.089 | 1/9 |
| beta_13_30 | 13-30 | 0.588 +/- 0.120 | 0.570 +/- 0.132 | -0.017 | 3/9 |
| mu_beta_8_30 | 8-30 | 0.606 +/- 0.140 | 0.578 +/- 0.158 | +0.001 | 3/9 |

- Best mean accuracy: **mu_beta_8_30** (0.606), +0.001 vs the 8-32 Hz reference - essentially unchanged in mean accuracy.

## Interpretation (modest)

- Scores are reported as mean +/- between-subject standard deviation. Because
  each condition uses the same subjects, the tables also show paired counts of
  subjects whose accuracy improved. With only 9 subjects, interpret these
  patterns descriptively rather than as confirmatory evidence.
- Excluding the first 0.5 s after the cue produced a modest exploratory
  improvement for CSP + LDA: w_0.5_4.0 increased mean accuracy by
  +0.032 and improved 8/9 subjects.
- Frequency-band narrowing offered no consistent overall gain: 8-30 Hz was
  essentially unchanged, beta-only was slightly lower on average with strong
  subject variation, and mu-only was lower overall.
- Conditions were compared on the same held-out test session, so the reported
  'best' condition is a post-hoc exploratory observation, not a configuration
  selected on training data or a validated replacement for the main protocol.
- This is an optional robustness check, not a new benchmark result. The
  headline CSP + LDA and EEGNet numbers remain those in `results/csp_lda/`,
  `results/eegnet/`, and `results/comparison/`.

## Notes

- One factor changes per sweep; the other is held at the Step 7 baseline.
- Time windows are produced by cropping the baseline epoch's sample axis,
  which is numerically identical to re-epoching that sub-window (band-pass is
  applied to the continuous signal before epoching; no per-epoch baseline).
- Frequency bands are produced by re-running the reusable workflow with the
  band swapped (MOABB re-filters from the local cache; no re-download).
- Analysis-only: no existing result file is modified; outputs live under
  `results/sensitivity/`. Subject-wise numbers: the two CSV tables; full
  machine-readable detail: `sensitivity_summary.json`.
