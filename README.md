# Motor Imagery EEG Decoding Across Sessions

Four-class motor imagery decoding on BCI Competition IV-2a (`BNCI2014_001`),
comparing CSP + LDA, a Riemannian tangent-space classifier, and EEGNet. Each
subject gets their own models, trained on the first recording session and
tested on the second, which was recorded on a different day. Results are
reported for every subject, not just as an average.

The general report, with methods, and all results, is in
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Results

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| CSP + LDA | 0.606 +/- 0.147 | 0.575 +/- 0.169 |
| Tangent space | **0.670 +/- 0.118** | **0.660 +/- 0.122** |
| EEGNet (mean over 3 seeds) | 0.546 +/- 0.196 | 0.538 +/- 0.201 |

Values are mean +/- standard deviation over the nine subjects; chance is 0.25.
Tangent space is ahead of CSP + LDA by 0.064 and of EEGNet by 0.124 on
average, each on seven of nine subjects. Wilcoxon signed-rank tests give
p = 0.039 and p = 0.020, or 0.078 and 0.059 after Holm correction for the
three comparisons, so with this few subjects the ranking is consistent but not
established. EEGNet against CSP + LDA gives p = 0.148.

![Subject-wise held-out accuracy comparison of the three models](results/comparison/accuracy_comparison.png)

A few things the per-subject results show:

- Subjects differ far more than models or seeds do. Across subjects,
  CSP + LDA ranges from 0.323 to 0.771, tangent space from 0.490 to 0.823,
  and EEGNet from 0.292 to 0.831, while EEGNet's spread over seeds is 0.039
  or less for seven of the nine subjects.
- Tangent space gains most over CSP + LDA on subjects 5, 7, and 3 (+0.108 to
  +0.167) and is slightly behind only on subjects 8 and 9, by less than 0.02.
- EEGNet's shortfall comes mostly from subjects 2, 4, and 6, where it is 0.09
  to 0.24 behind CSP + LDA. On subject 3 it is the best of the three (0.831,
  against 0.823 for tangent space and 0.715 for CSP + LDA).
- On subjects 2, 4, 5, and 6, EEGNet's training accuracy keeps rising while
  its validation loss stays close to the chance-level value (ln 4 = 1.386),
  even though the validation run comes from the same day as the training
  data. With 240 training trials, it finds nothing that generalizes for these
  subjects.
- CSP + LDA and EEGNet confuse feet and tongue the most, labeling 25% and 28%
  of feet trials as tongue; tangent space does so for 15%. EEGNet recognizes
  only 42% of feet trials, against 67% for CSP + LDA and 75% for tangent
  space.
- During hand imagery, mu (8-12 Hz) power drops over the hemisphere opposite
  the hand, while feet and tongue imagery raise it. The three subjects every
  model decodes worst (2, 5, and 6) show little or no drop, though subject 8
  is decoded well without one.

![Mu and beta power change from baseline, averaged over subjects and sessions](results/erd/figures/scalp_maps.png)

## How It Works

The dataset has 9 subjects, each with two sessions of 288 trials (72 per
class: left hand, right hand, feet, tongue), recorded from 22 EEG channels at
250 Hz. All three models get the same input: an 8-32 Hz band-pass, the 4 s
after the cue, no resampling, and no EOG channels.

- CSP + LDA: 8 CSP components, log-variance features, and an LDA classifier,
  fit on the training session.
- Tangent space: the covariance matrix of each trial (OAS shrinkage),
  mapped to the tangent space at the Riemannian mean of the training trials,
  then logistic regression, fit on the training session.
- EEGNet: braindecode's EEGNet (`F1 = 8`, `D = 2`, `F2 = 16`, 0.5 s temporal
  kernel, dropout 0.5), trained with AdamW on five runs of the training
  session, with the sixth run used for validation. Each continuous run is
  standardized with a running mean and variance before the trials are cut
  out. Every subject is trained with seeds 42, 43, and 44, and the reported
  score is the mean.

The mu and beta analysis uses a wider 1-45 Hz band-pass and Morlet wavelets,
and gives power as percent change from a baseline before the cue.

## Setup

Python 3.11. Install PyTorch first, then the rest:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The first line is for CUDA 12.6. For CPU-only or another CUDA version, take
the command from [pytorch.org](https://pytorch.org/get-started/locally/).
`requirements.txt` pins the versions used for the committed results.

## Running

From the repository root:

```powershell
python scripts/validate_dataset.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/preprocess_subject.py --subjects 1
python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/analyze_cross_session.py
python scripts/run_tangent_space.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/plot_eegnet.py
python scripts/compare_models.py
python scripts/analyze_erd.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/plot_erd.py
```

`validate_dataset.py` checks the dataset structure and class balance, and on
the first run downloads the dataset through MOABB into `data/`.
`preprocess_subject.py` runs the preprocessing on one subject as a check.
`run_csp_lda.py`, `run_tangent_space.py`, and `run_eegnet.py` train and test
the models; EEGNet does 27 runs (9 subjects, 3 seeds).
`analyze_cross_session.py` compares CSP + LDA's cross-validation accuracy
within the training session with its test accuracy. `plot_eegnet.py` and
`compare_models.py` make the figures and the three-model comparison.
`analyze_erd.py` computes the mu and beta power changes, and `plot_erd.py`
draws them. Colors,
figure sizes, and resolution are set in
[`configs/figures.yaml`](configs/figures.yaml).

## Outputs

- Dataset checks: [`results/data_validation/summary.md`](results/data_validation/summary.md)
- Preprocessing check: [`results/preprocessing/summary.md`](results/preprocessing/summary.md)
- CSP + LDA: [`results/csp_lda/summary.md`](results/csp_lda/summary.md), with the cross-session gap in [`results/csp_lda/cross_session_analysis.md`](results/csp_lda/cross_session_analysis.md)
- Tangent space: [`results/tangent_space/summary.md`](results/tangent_space/summary.md)
- EEGNet: [`results/eegnet/summary.md`](results/eegnet/summary.md), with predictions and training logs for every subject and seed under `results/eegnet/subject_XX/seed_SS/` and figures in [`results/eegnet/figures/`](results/eegnet/figures/)
- Comparison: [`results/comparison/model_comparison.md`](results/comparison/model_comparison.md)
- Mu and beta power: [`results/erd/summary.md`](results/erd/summary.md), with figures in [`results/erd/figures/`](results/erd/figures/)

## Repository Layout

```text
.
├── TECHNICAL_REPORT.md   
├── requirements.txt
├── configs/              preprocessing and figure settings
├── eeg_bci/              config, preprocessing, models, EEGNet training, metrics
├── scripts/              
├── results/              summaries, predictions, metrics, figures
└── data/                 
```
