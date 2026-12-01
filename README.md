# Motor Imagery EEG Decoding Across Sessions

Four-class motor imagery decoding on BCI Competition IV-2a (`BNCI2014_001`),
comparing CSP + LDA with EEGNet. Each subject gets their own models, trained on
the first recording session and tested on the second, which was recorded on a
different day. Results are reported for every subject, not just as an average.

The general report, with methods, and all results, is in
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Results

| Model | Test accuracy | Test macro-F1 | Subjects with higher accuracy |
| --- | ---: | ---: | ---: |
| CSP + LDA | **0.606 +/- 0.147** | **0.575 +/- 0.169** | 6/9 |
| EEGNet | 0.546 +/- 0.196 | 0.538 +/- 0.201 | 2/9 |

Values are mean +/- standard deviation over the nine subjects; chance is 0.25.
Subject 5 was a tie. CSP + LDA is 0.060 ahead on average, but a Wilcoxon
signed-rank test over the nine subjects gives p = 0.148, so with this few
subjects the difference isn't reliable.

![Subject-wise held-out accuracy comparison](results/comparison/accuracy_comparison.png)

A few things the per-subject results show:

- Subjects differ far more than models or seeds do. CSP + LDA ranges from
  0.323 to 0.771 across subjects and EEGNet from 0.292 to 0.831, while
  EEGNet's spread over seeds is 0.039 or less for seven of the nine subjects.
- EEGNet's shortfall comes mostly from subjects 2, 4, and 6, where it is 0.09
  to 0.24 behind. On subject 3 it is clearly better (0.831 against 0.715).
- On subjects 2, 4, 5, and 6, EEGNet's training accuracy keeps rising while
  its validation loss stays close to the chance-level value (ln 4 = 1.386),
  even though the validation run comes from the same day as the training
  data. With 240 training trials, it finds nothing that generalizes for these
  subjects.
- Both models confuse feet and tongue the most. EEGNet recognizes only 42% of
  feet trials, against 67% for CSP + LDA.

## How It Works

The dataset has 9 subjects, each with two sessions of 288 trials (72 per
class: left hand, right hand, feet, tongue), recorded from 22 EEG channels at
250 Hz. Both models get the same input: an 8-32 Hz band-pass, the 4 s after
the cue, no resampling, and no EOG channels. 

- CSP + LDA: 8 CSP components, log-variance features, and an LDA classifier,
  fit on the training session.
- EEGNet: braindecode's EEGNet (`F1 = 8`, `D = 2`, `F2 = 16`, 0.5 s temporal
  kernel, dropout 0.5), trained with AdamW on five runs of the training
  session, with the sixth run used for validation. Each continuous run is
  standardized with a running mean and variance before the trials are cut
  out. Every subject is trained with seeds 42, 43, and 44, and the reported
  score is the mean.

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
python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/plot_eegnet.py
python scripts/compare_models.py
```

`validate_dataset.py` checks the dataset structure and class balance, and on
the first run downloads the dataset through MOABB into `data/`.
`preprocess_subject.py` runs the preprocessing on one subject as a check.
`run_csp_lda.py` and `run_eegnet.py` train and test the models; EEGNet does 27
runs (9 subjects, 3 seeds). `analyze_cross_session.py` compares CSP + LDA's
cross-validation accuracy within the training session with its test accuracy.
`plot_eegnet.py` and `compare_models.py` make the figures and the model
comparison. Colors, figure sizes, and resolution are set in
[`configs/figures.yaml`](configs/figures.yaml).

## Outputs

- Dataset checks: [`results/data_validation/summary.md`](results/data_validation/summary.md)
- Preprocessing check: [`results/preprocessing/summary.md`](results/preprocessing/summary.md)
- CSP + LDA: [`results/csp_lda/summary.md`](results/csp_lda/summary.md), with the cross-session gap in [`results/csp_lda/cross_session_analysis.md`](results/csp_lda/cross_session_analysis.md)
- EEGNet: [`results/eegnet/summary.md`](results/eegnet/summary.md), with predictions and training logs for every subject and seed under `results/eegnet/subject_XX/seed_SS/` and figures in [`results/eegnet/figures/`](results/eegnet/figures/)
- Comparison: [`results/comparison/model_comparison.md`](results/comparison/model_comparison.md)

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
