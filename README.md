# EEG Motor Imagery BCI Decoding

This repository implements a subject-wise, cross-session benchmark for
four-class motor imagery decoding on **BCI Competition IV-2a /
BNCI2014_001**. It compares a classical CSP + LDA pipeline with EEGNet, then
examines session transfer, class confusions, subject variability, and
model-specific failure cases.

The main protocol trains one model per subject on session `0train` and evaluates
once on the held-out `1test` session. Fitted preprocessing and model-selection
statistics are restricted to the training session.

For the full protocol, results, caveats, and references, see the
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Headline Results

| Model | Held-out accuracy | Held-out macro-F1 | Higher by subject |
| --- | ---: | ---: | ---: |
| CSP + LDA | **0.606 +/- 0.147** | **0.575 +/- 0.169** | 7/9 |
| EEGNet | 0.547 +/- 0.224 | 0.537 +/- 0.237 | 2/9 |

Values are mean +/- sample standard deviation across nine subjects; chance
accuracy is 0.25. The mean EEGNet-minus-CSP accuracy difference is -0.058.
These are descriptive results from one fixed protocol, not a statistical claim
that one model family is universally superior.

![Subject-wise held-out accuracy comparison](results/comparison/accuracy_comparison.png)

Key observations:

- CSP + LDA is the stronger average baseline in this small-sample
  cross-session setting.
- Performance is strongly subject dependent: CSP + LDA accuracy ranges from
  0.323 to 0.771, while EEGNet ranges from 0.236 to 0.868.
- Subject 5 is difficult for both models. Subject 7 is the clearest
  EEGNet-specific failure in this run: CSP + LDA reaches 0.545, while EEGNet
  reaches 0.236 with a pronounced train-validation overfitting trajectory.
- Pooled errors concentrate around the left/right-hand pair and the
  feet/tongue pair for both models.
- A CSP + LDA time-window sweep found a post-hoc increase from 0.606 to 0.638
  mean accuracy when the first 0.5 seconds after the cue were excluded. This is
  exploratory because the conditions were compared on the held-out session.

## Setup

Requires Python 3.11.

```powershell
conda env create -f environment.yml
conda activate BCI
```

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for GPU-specific PyTorch setup
and exact dependency information.

## Dataset and Evaluation Protocol

[BCI Competition IV-2a / BNCI2014_001](https://www.bbci.de/competition/iv/) is a
public four-class motor imagery EEG dataset with:

- 9 subjects.
- 2 sessions per subject.
- 22 EEG channels sampled at 250 Hz.
- 4 classes: left hand, right hand, both feet, and tongue.
- 576 balanced trials per subject: 288 per session and 72 per class per
  session.

The frozen main preprocessing configuration uses 22 EEG channels, an 8-32 Hz
band-pass, the dataset's [2.0, 6.0] s interval (the full 0-4 s imagery period
after the cue), no resampling, and seed 42. EOG channels are excluded.

CSP and LDA are fit only on `0train`. EEGNet uses a stratified 20% validation
split from `0train`, computes channel-wise standardization from its optimization
subset only, and restores the checkpoint with the best validation accuracy.
The `1test` session is untouched until final evaluation.

## Baseline: CSP + LDA

Common Spatial Patterns produces eight log-variance spatial features, followed
by SVD-based Linear Discriminant Analysis. No model hyperparameter search is
performed. A five-fold stratified cross-validation score within `0train` is
recorded as a diagnostic alongside the held-out result.

## Deep Learning: EEGNet

The compact convolutional baseline uses EEGNet-8,2 (`F1=8`, `D=2`, `F2=16`),
kernel length 64, dropout 0.25, and AdamW. Early stopping uses training-session
validation accuracy. The architecture and training settings are fixed across
subjects rather than tuned to repair individual failures.

EEGNet's recorded final training accuracy is reported only as a trajectory
diagnostic. The restored validation-selected checkpoint is used for held-out
prediction.

## Reproduce

From the repository root, after activating the `BCI` environment:

```powershell
python scripts/validate_dataset.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/preprocess_subject.py --subjects 1
python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/analyze_cross_session.py
python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/compare_models.py
python scripts/analyze_errors.py
```

Optional CSP + LDA signal-processing sensitivity:

```powershell
python scripts/analyze_sensitivity.py
```

The first data command downloads the dataset through MOABB/MNE into the
project-relative `data/` cache. Raw EEG, cached arrays, and model weights are
ignored by Git. The small result summaries, predictions, and figures are
committed and can be inspected without rerunning training.

## Result Artifacts

- Dataset checks: [`results/data_validation/summary.md`](results/data_validation/summary.md)
- Preprocessing check: [`results/preprocessing/summary.md`](results/preprocessing/summary.md)
- CSP + LDA: [`results/csp_lda/summary.md`](results/csp_lda/summary.md)
- Cross-session diagnostic: [`results/csp_lda/cross_session_analysis.md`](results/csp_lda/cross_session_analysis.md)
- EEGNet: [`results/eegnet/summary.md`](results/eegnet/summary.md)
- Consolidated comparison: [`results/comparison/model_comparison.md`](results/comparison/model_comparison.md)
- Error analysis: [`results/error_analysis/summary.md`](results/error_analysis/summary.md)
- Exploratory sensitivity: [`results/sensitivity/summary.md`](results/sensitivity/summary.md)

Each result directory also contains machine-readable JSON/CSV artifacts and
figures.

## Repository Layout

```text
.
├── README.md
├── TECHNICAL_REPORT.md
├── environment.yml
├── requirements.txt
├── requirements.lock.txt
├── configs/
│   └── preprocessing.yaml
├── eeg_bci/                # reusable package: config, preprocessing, models, deep, evaluation
├── scripts/
│   ├── validate_dataset.py
│   ├── preprocess_subject.py
│   ├── run_csp_lda.py
│   ├── run_eegnet.py
│   ├── analyze_cross_session.py
│   ├── compare_models.py
│   ├── analyze_errors.py
│   └── analyze_sensitivity.py
├── results/
│   ├── data_validation/
│   ├── preprocessing/
│   ├── csp_lda/
│   ├── eegnet/
│   ├── comparison/
│   ├── error_analysis/
│   └── sensitivity/
├── data/                   # local dataset cache, not committed
└── .gitignore
```

## Scope and Limitations

- Results cover nine subjects from one public dataset using within-subject
  cross-session evaluation.
- Models use fixed settings and one random seed; no nested hyperparameter search
  was performed.
- The sensitivity analysis is post-hoc and exploratory.
- This is an offline benchmark, not a real-time or clinical validation.

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for detailed interpretation,
reproducibility notes, threats to validity, and references.
