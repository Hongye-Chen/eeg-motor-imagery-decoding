# EEG Motor Imagery BCI Decoding

This repository contains a reproducible motor imagery EEG decoding project using
the **BCI Competition IV-2a / BNCI2014_001** dataset. The project is structured
around a standard EEG BCI workflow: dataset validation, classical decoding
baselines, lightweight deep learning models, subject-wise evaluation,
cross-session evaluation, and error analysis.

## Project Scope

The current repository includes the environment specification, dependency
records, the dataset validation workflow, a reusable preprocessing workflow that
produces model-ready epochs, and a subject-wise classical CSP + LDA decoding
baseline.
Additional models and analysis components are added as the decoding pipeline
develops.

## Environment

The project uses a dedicated conda environment named `BCI` with Python 3.11.

```powershell
conda create -n BCI python=3.11 -y
conda deactivate
conda activate BCI
```

Install dependencies:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

For a CPU-only setup, install `torch` without the CUDA index before installing
the remaining requirements.

## Dataset

[BCI Competition IV-2a / BNCI2014_001](https://www.bbci.de/competition/iv/) is a
4-class motor imagery EEG dataset with:

- 9 subjects.
- 2 sessions per subject.
- 22 EEG channels sampled at 250 Hz.
- 4 classes: left hand, right hand, both feet, and tongue.

The raw dataset is downloaded through MOABB/MNE and stored under the local
`data/` directory, which is excluded from version control.

## Data Validation

Run the validation workflow:

```powershell
python scripts/validate_dataset.py --subjects 1 2 3 4 5 6 7 8 9
```

The script checks:

- Subject count.
- Session/run structure.
- EEG channel count.
- Sampling rate.
- Motor imagery labels.
- Per-class trial counts.
- Example epoch and PSD diagnostics.

Validation outputs are saved under `results/data_validation/`.

The current validation run confirms that all 9 subjects match the expected
dataset structure: 2 sessions, 22 EEG channels, 250 Hz sampling rate, and
balanced trials across the four motor imagery classes.

## Preprocessing

A reusable preprocessing workflow (`eeg_bci/`) converts the recordings into
model-ready epochs using a fixed configuration (`configs/preprocessing.yaml`):
22 EEG channels, an 8-32 Hz band-pass, a [2.0, 6.0] s epoch window, and an
explicit 4-class label mapping. Session labels are preserved so the
`0train -> 1test` cross-session split is made without data leakage.

```powershell
python scripts/preprocess_subject.py --subjects 1
```

This builds `X` (trials x 22 channels x time) and integer labels `y`, prints the
shapes and label mapping, and writes a summary to `results/preprocessing/`. Only
fixed per-trial operations are applied, so no information leaks between the train
and test sessions.

## Baseline: CSP + LDA

The first classical baseline applies Common Spatial Patterns (CSP) for spatial
filtering followed by Linear Discriminant Analysis (LDA), evaluated per subject
on the `0train -> 1test` cross-session split. CSP is fit on the training session
only and applied to the held-out test session, so no test data informs any fitted
transform.

```powershell
python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9
```

Across all 9 subjects the baseline reaches a mean test accuracy of
**0.61 +/- 0.15** and mean macro-F1 of **0.58 +/- 0.17** (chance level 0.25),
with strong between-subject variability (best 0.77, weakest 0.32) that is
characteristic of motor-imagery BCI. Per-subject metrics, confusion matrices, a
per-subject score table (`subject_scores.csv`), and the figure below are written
under `results/csp_lda/`.

![CSP + LDA subject-wise accuracy and macro-F1](results/csp_lda/subject_wise_scores.png)

### Cross-session stability

Because CSP is fit only on `0train` and tested on `1test`, the per-subject gap
between training-session cross-validation and held-out test accuracy is used as
a diagnostic proxy for cross-session transfer. On average the drop is modest
(**+0.05 +/- 0.12**), but it separates the subjects into interpretable groups: a
*session-shift* pattern where within-session accuracy is high yet drops on the
held-out session (S7 0.81 -> 0.55, S3 0.84 -> 0.72), a *weak-separability*
pattern that is low even within a session (S5, S6), and subjects with a small or
negative session gap (S1, S4, S9). This step reads the saved baseline results
only - it does not retrain - and writes
`results/csp_lda/cross_session_analysis.md` plus the figure below.

```powershell
python scripts/analyze_cross_session.py
```

![CSP + LDA cross-session generalization gap](results/csp_lda/cross_session_gap.png)

## Repository Layout

```text
.
├── README.md
├── environment.yml
├── requirements.txt
├── requirements.lock.txt
├── configs/
│   └── preprocessing.yaml
├── eeg_bci/                # reusable package: config, preprocessing, models, evaluation
├── scripts/
│   ├── validate_dataset.py
│   ├── preprocess_subject.py
│   ├── run_csp_lda.py
│   └── analyze_cross_session.py
├── results/
│   ├── data_validation/
│   ├── preprocessing/
│   └── csp_lda/
├── data/                   # local dataset cache, not committed
└── .gitignore
```

## Reproducibility Notes

- `environment.yml` records the conda environment name and Python version.
- `requirements.txt` records the main dependencies.
- `requirements.lock.txt` records the exact package versions from the current setup.
- Raw EEG files, cache directories, logs, and model artifacts are excluded from Git.
