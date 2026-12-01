# Motor Imagery EEG Decoding Across Sessions

## Abstract

This project compares CSP + LDA and EEGNet for four-class motor imagery
decoding on BCI Competition IV-2a (`BNCI2014_001`). Each of the nine subjects
gets their own models, trained on the first recording session and tested on
the second. Both models see the same channels, band-pass, epoch window, and
labels. EEGNet is trained with three seeds per subject, and its score is the
mean over seeds.

Across subjects, CSP + LDA reached **0.606 +/- 0.147** test accuracy (macro-F1
**0.575 +/- 0.169**) and EEGNet **0.546 +/- 0.196** (macro-F1
**0.538 +/- 0.201**). CSP + LDA scored higher on six subjects, EEGNet on two,
and one was a tie. A Wilcoxon signed-rank test on the per-subject accuracies
gave p = 0.148. Most of EEGNet's shortfall comes from subjects 2, 4, and 6,
where it fit the training trials well but did much worse on a held-out run of
the same session.

## 1. Goal

Motor imagery EEG differs a lot between people and between recording days, so
a single average accuracy hides most of what matters. The goal was a benchmark
that trains on one session, tests on the other, and reports every subject
separately. Within that setup, the project compares a classical pipeline
(CSP + LDA) with a compact convolutional network (EEGNet), and looks at which
classes each model confuses and how EEGNet behaves during training.

## 2. Dataset

[BCI Competition IV-2a / BNCI2014_001](https://www.bbci.de/competition/iv/)
[1] has 9 subjects, each recorded in two sessions (`0train` and `1test`) on
different days. A session has 6 runs of 48 trials, 288 trials in all and 72
per class. The four classes are left hand, right hand, both feet, and tongue.
The EEG comes from 22 channels sampled at 250 Hz; the EOG channels are not
used.

That gives 288 training and 288 test trials per subject, and 2,592 test trials
over all subjects. The dataset structure and class balance were checked for
every subject; see [`results/data_validation/`](results/data_validation/).

## 3. Protocol

### 3.1 Preprocessing

Both models use the same preprocessing, set in
[`configs/preprocessing.yaml`](configs/preprocessing.yaml):

| Setting | Value |
| --- | --- |
| Channels | 22 EEG (EOG excluded) |
| Sampling rate | 250 Hz, no resampling |
| Band-pass | 8-32 Hz |
| Epoch window | 2.0-6.0 s after trial start, i.e. from the cue (t = 2 s) to 4 s after it |
| Samples per epoch | 1,001 |
| Labels | left hand = 0, right hand = 1, feet = 2, tongue = 3 |
| Split | train on `0train`, test on `1test` |
| Seeds | 42 in the shared configuration; EEGNet uses 42, 43, and 44 |

### 3.2 Keeping the Test Session Separate

Nothing from `1test` is used to fit a model or to pick an EEGNet checkpoint.

- CSP and LDA are fit on `0train` only. The CSP diagnostic in Section 5.3 uses
  five-fold cross-validation inside `0train`.
- For EEGNet, the last run of `0train` (48 trials, 12 per class) is the
  validation set, and the other five runs (240 trials) are used for training.
  Early stopping and checkpoint selection look only at validation accuracy.

## 4. Models

### 4.1 CSP + LDA

Common Spatial Patterns [2] with 8 components and no covariance
regularization, log-variance features, and an LDA classifier with the SVD
solver. No hyperparameters were searched.

### 4.2 EEGNet

The network is braindecode's EEGNet [3, 5] with `F1 = 8`, `D = 2`, and
`F2 = 16`. The temporal kernel is 125 samples long (0.5 s, half the sampling
rate) and dropout is 0.5, as in the within-subject setup of the EEGNet paper
[3]. BatchNorm momentum is 0.1.

Training uses AdamW (learning rate 0.001, weight decay 0.0001) with batches of
64 for up to 500 epochs. Early stopping waits 75 epochs for validation
accuracy to improve. The first 20 epochs can't be chosen as the final
checkpoint, and training always runs for at least 100 epochs, so the choice
made on a 48-trial validation set isn't driven by the noisy early epochs. The
best checkpoint is restored before testing.

The input first goes through exponential moving standardization [4]: each
continuous run is standardized sample by sample with a running mean and
variance, after band-pass filtering and before the trials are cut out
(`factor_new = 0.001`, initialized from the first 1,000 samples,
`eps = 0.0001`, in microvolts).

### 4.3 Metrics

Test accuracy and macro-F1 are the main metrics; chance accuracy is 0.25.
Per-class F1 and confusion matrices are reported as well. An EEGNet subject
score is the mean over its three seeds, and its spread is the sample standard
deviation over those seeds. Means and standard deviations across subjects also
use the sample standard deviation.

The models are compared with a single test: a two-sided Wilcoxon signed-rank
test on the nine paired subject accuracies (EEGNet's seed mean against
CSP + LDA), with an exact p-value. Pairs with zero difference are dropped. 

## 5. Results

### 5.1 Overall

| Model | Test accuracy | Test macro-F1 | Subjects with higher accuracy |
| --- | ---: | ---: | ---: |
| CSP + LDA | **0.606 +/- 0.147** | **0.575 +/- 0.169** | 6/9 |
| EEGNet (mean over 3 seeds) | 0.546 +/- 0.196 | 0.538 +/- 0.201 | 2/9 |

On average EEGNet scored 0.060 lower in accuracy and 0.037 lower in macro-F1.
It was ahead on subject 3 (+0.116) and, barely, on subject 8 (+0.002); on
subject 5 both models got exactly 0.323. The Wilcoxon test gave W = 7.0 and
p = 0.148 on the eight non-zero differences. Nine subjects is a small sample
for this test, so the result doesn't show a reliable difference, and it
doesn't show that the models are equal either.

![Subject-wise held-out accuracy comparison](results/comparison/accuracy_comparison.png)

The full comparison tables are in
[`results/comparison/model_comparison.md`](results/comparison/model_comparison.md).

### 5.2 Per Subject

| Subject | CSP test acc | EEGNet test acc | EEGNet - CSP | EEGNet best val acc | EEGNet final train acc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.740 | 0.661 +/- 0.037 | -0.079 | 0.722 | 0.922 |
| 2 | 0.528 | 0.292 +/- 0.014 | -0.236 | 0.375 | 0.714 |
| 3 | 0.715 | 0.831 +/- 0.005 | +0.116 | 0.778 | 0.974 |
| 4 | 0.639 | 0.435 +/- 0.030 | -0.204 | 0.514 | 0.882 |
| 5 | 0.323 | 0.323 +/- 0.094 | +0.000 | 0.444 | 0.747 |
| 6 | 0.486 | 0.392 +/- 0.022 | -0.094 | 0.438 | 0.808 |
| 7 | 0.545 | 0.534 +/- 0.081 | -0.012 | 0.625 | 0.915 |
| 8 | 0.705 | 0.707 +/- 0.017 | +0.002 | 0.750 | 0.932 |
| 9 | 0.771 | 0.738 +/- 0.039 | -0.032 | 0.812 | 0.944 |


Subjects differ far more than seeds do. CSP + LDA ranges from 0.323 to 0.771
and EEGNet from 0.292 to 0.831. For seven subjects, EEGNet's spread over seeds
is 0.039 or less (0.081 for subject 7 and 0.094 for subject 5), and its mean
accuracy over subjects is 0.545, 0.536, and 0.557 for the three seeds.

### 5.3 Cross-Session Gap for CSP + LDA

To see how much CSP + LDA loses between sessions, its five-fold
cross-validation accuracy within `0train` was compared with its test accuracy
on `1test`. The gap (cross-validation minus test) averaged
**+0.054 +/- 0.116**. Subject 7 had the largest gap: 0.806 in
cross-validation against 0.545 on the test session (+0.261). Subject 3 also
dropped, from 0.844 to 0.715 (+0.128). Subjects 5 and 6 were already weak
within the training session, so their low test scores come from poor class
separation with these features rather than only from the change of session.

![CSP + LDA cross-session diagnostic](results/csp_lda/cross_session_gap.png)


### 5.4 Per Class

| Class | CSP mean F1 | EEGNet mean F1 | EEGNet - CSP |
| --- | ---: | ---: | ---: |
| Left hand | 0.500 | 0.575 | +0.075 |
| Right hand | 0.606 | 0.580 | -0.025 |
| Feet | 0.594 | 0.452 | -0.141 |
| Tongue | 0.601 | 0.544 | -0.056 |

Per-class F1 is averaged over subjects (for EEGNet, over seeds first). Both
models mix up feet and tongue the most: CSP + LDA labels 25% of feet trials as
tongue, EEGNet 28%. EEGNet gets only 42% of feet trials right, against 67% for
CSP + LDA, the lowest recall of any class for either model. Its mistakes are
also spread more widely: it puts 14% and 15% of feet trials into the two hand
classes, where CSP + LDA puts 4% into each. On the other hand, EEGNet
recognizes left-hand trials better (58% against 48%).

![Pooled confusion matrices of CSP + LDA and EEGNet](results/comparison/confusion_comparison.png)

### 5.5 How EEGNet Trains

The training logs split the subjects into two groups.

| Subjects | EEGNet test acc | Best val acc | Final train acc | Lowest val loss |
| --- | ---: | ---: | ---: | ---: |
| 1, 3, 7, 8, 9 | 0.534-0.831 | 0.625-0.812 | 0.915-0.974 | 0.65-0.82 |
| 2, 4, 5, 6 | 0.292-0.435 | 0.375-0.514 | 0.714-0.882 | 1.11-1.36 |

The accuracies are per-subject means over seeds; the lowest validation loss is
the minimum over all epochs and seeds of a subject. Each cell gives the range
across the subjects in the group.

For subjects 2, 4, 5, and 6, training accuracy keeps climbing, but accuracy on
the validation run, which was recorded on the same day as the training trials,
stays far behind. The lowest validation loss they reach is 1.11-1.36, close to
ln 4 = 1.386, the loss of a model that guesses uniformly over the four
classes; the other five subjects get down to 0.65-0.82. So for these four
subjects EEGNet learns to fit the 240 training trials but finds nothing that
carries over to another run of the same session, and the test session looks
the same. In none of the 27 runs did a validation epoch put 90% or more of the
trials into one class, so the low scores don't come from the network
predicting a single class for everything.

![EEGNet training and validation accuracy per epoch, one seed per subject](results/eegnet/figures/training_curves.png)

![EEGNet validation loss per epoch, one seed per subject](results/eegnet/figures/validation_loss.png)

![EEGNet confusion matrices per subject, summed over seeds](results/eegnet/figures/confusion_matrices.png)

## 6. Interpretation

CSP + LDA is ahead on average, by 0.060 in accuracy and on six of nine
subjects, but with nine subjects the paired test can't confirm that this is a
systematic difference (p = 0.148).

EEGNet's shortfall isn't spread evenly. It is within 0.08 of CSP + LDA or
ahead on six subjects, with a clear gain on subject 3 (+0.116), and 0.09 to
0.24 behind on subjects 2, 4, and 6.

On the subjects where EEGNet does badly, it fails to generalize even within
the training session. A likely reason is that 240 trials (60 per class) are
too few for it, although this project doesn't test that directly. The MOABB
benchmark [5] points the same way: with its published settings, EEGNet also
scored below CSP + LDA on this dataset (0.605 against 0.660 four-class
accuracy, under within-session cross-validation), and deep models there
generally needed more than 150 trials per class.

Differences between subjects (a standard deviation of 0.15-0.20 across
subjects) are much larger than differences between EEGNet seeds (mostly under
0.04), which is why the per-subject tables say more than the averages.

## 7. Limitations

- One dataset with nine subjects. The results may not carry over to other
  recording setups, paradigms, or populations.
- Only within-subject evaluation; transfer to new subjects or datasets isn't
  tested.
- No hyperparameter search for either model, and EEGNet's seed variance comes
  from just three seeds.
- EEGNet trains on 240 trials and picks its checkpoint on 48. One validation
  trial changes accuracy by 0.021, so checkpoint selection is noisy.
- The model inputs aren't identical: EEGNet gets exponential moving
  standardization on top of the shared preprocessing, and CSP + LDA doesn't.
- One paired test on nine subjects has little power, and there are no
  confidence intervals.
- The EOG channels are left out, but there is no ICA or other artifact
  removal.
- Everything is offline: no streaming, latency measurements, calibration
  session, user feedback, or clinical testing.
- GPU results can vary slightly across hardware and library versions, even
  with fixed seeds and deterministic cuDNN settings.

## 8. Reproducing the Results

The project uses Python 3.11. In a fresh environment:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The first line installs PyTorch for CUDA 12.6. For CPU-only or another CUDA
version, use the matching command from
[pytorch.org](https://pytorch.org/get-started/locally/). `requirements.txt`
pins the package versions used to produce the results in `results/`.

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

`run_eegnet.py` trains every subject with seeds 42, 43, and 44 (27 runs) and
only writes numbers. `plot_eegnet.py` draws the EEGNet figures into
`results/eegnet/figures/`, and `compare_models.py` writes the comparison to
`results/comparison/`. Colors, figure sizes, and resolution are set in
[`configs/figures.yaml`](configs/figures.yaml).

The first data command downloads the dataset through MOABB/MNE into `data/`.
Raw EEG, cached arrays, and model weights are not in Git; the summaries,
predictions, metrics, and figures under `results/` are, so the results can be
checked without retraining. The main machine-readable files are:

- [`results/csp_lda/summary.json`](results/csp_lda/summary.json)
- [`results/csp_lda/cross_session_analysis.json`](results/csp_lda/cross_session_analysis.json)
- [`results/eegnet/summary.json`](results/eegnet/summary.json)
- [`results/comparison/model_comparison.json`](results/comparison/model_comparison.json)

## 9. Conclusion

On this cross-session benchmark, CSP + LDA reached a higher mean accuracy than
EEGNet (0.606 against 0.546, averaged over three seeds), but nine subjects are
not enough to call the difference reliable. EEGNet is close to CSP + LDA, or
better, on most subjects and falls well behind on subjects 2, 4, and 6, where
it doesn't generalize beyond its 240 training trials. Looking only at the
averages would miss most of this.

## References

1. Tangermann, M. et al. "Review of the BCI Competition IV." *Frontiers in
   Neuroscience* 6, 55 (2012).
   https://doi.org/10.3389/fnins.2012.00055
2. Ramoser, H., Müller-Gerking, J., and Pfurtscheller, G. "Optimal spatial
   filtering of single trial EEG during imagined hand movement." *IEEE
   Transactions on Rehabilitation Engineering* 8(4), 441-446 (2000).
   https://doi.org/10.1109/86.895946
3. Lawhern, V. J. et al. "EEGNet: a compact convolutional neural network for
   EEG-based brain-computer interfaces." *Journal of Neural Engineering* 15(5),
   056013 (2018). https://doi.org/10.1088/1741-2552/aace8c
4. Schirrmeister, R. T. et al. "Deep learning with convolutional neural
   networks for EEG decoding and visualization." *Human Brain Mapping* 38(11),
   5391-5420 (2017). https://doi.org/10.1002/hbm.23730
5. Chevallier, S. et al. "The largest EEG-based BCI reproducibility study for
   open science: the MOABB benchmark." arXiv:2404.15319 (2024).
   https://arxiv.org/abs/2404.15319
