# Motor Imagery EEG Decoding Across Sessions

## Abstract

This project compares three decoders for four-class motor imagery on BCI
Competition IV-2a (`BNCI2014_001`): CSP + LDA, a Riemannian tangent-space
pipeline with logistic regression, and EEGNet. Each of the nine subjects gets
their own models, trained on the first recording session and tested on the
second. All three models see the same channels, band-pass, epoch window, and
labels. EEGNet is trained with three seeds per subject, and its score is the
mean over seeds.

Tangent space reached the highest mean test accuracy, **0.670 +/- 0.118**
(macro-F1 **0.660 +/- 0.122**), ahead of CSP + LDA at **0.606 +/- 0.147**
(macro-F1 **0.575 +/- 0.169**) and EEGNet at **0.546 +/- 0.196** (macro-F1
**0.538 +/- 0.201**). It scored higher than each of the other two models on
seven of nine subjects. Wilcoxon signed-rank tests on the per-subject
accuracies gave p = 0.039 against CSP + LDA and p = 0.020 against EEGNet, or
0.078 and 0.059 after Holm correction for three tests; EEGNet against
CSP + LDA gave p = 0.148. Most of EEGNet's shortfall comes from subjects 2, 4,
and 6, where it fit the training trials well but did much worse on a held-out
run of the same session. Band-power maps show the expected mu drop over the
hemisphere opposite the imagined hand, and the three subjects every model
decodes worst show little or no such drop.

## 1. Goal

Motor imagery EEG differs a lot between people and between recording days, so
a single average accuracy hides most of what matters. The goal was a benchmark
that trains on one session, tests on the other, and reports every subject
separately. Within that setup, the project compares two classical pipelines,
CSP + LDA and a Riemannian tangent-space classifier, with a compact
convolutional network (EEGNet), and looks at which classes each model
confuses, how EEGNet behaves during training, and how the mu and beta rhythms
change during imagery.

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

All three models use the same preprocessing, set in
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

- CSP + LDA and Tangent space are fit on `0train` only, including the
  tangent-space reference point. The CSP diagnostic in Section 5.3 uses
  five-fold cross-validation inside `0train`.
- For EEGNet, the last run of `0train` (48 trials, 12 per class) is the
  validation set, and the other five runs (240 trials) are used for training.
  Early stopping and checkpoint selection look only at validation accuracy.

## 4. Models

### 4.1 CSP + LDA

Common Spatial Patterns [2] with 8 components and no covariance
regularization, log-variance features, and an LDA classifier with the SVD
solver. No hyperparameters were searched.

### 4.2 Tangent Space

Each trial is summarized by its 22 x 22 spatial covariance matrix, estimated
with Oracle Approximating Shrinkage (OAS). Covariance matrices don't lie in a
flat space, so they are mapped to the tangent space at the Riemannian mean of
the training covariances [3], which turns each trial into 253 features. A
logistic regression (`C = 1.0`, L-BFGS solver, at most 1,000 iterations)
classifies them. The pipeline uses pyRiemann and scikit-learn. 

### 4.3 EEGNet

The network is braindecode's EEGNet [4, 5] with `F1 = 8`, `D = 2`, and
`F2 = 16`. The temporal kernel is 125 samples long (0.5 s, half the sampling
rate) and dropout is 0.5, as in the within-subject setup of the EEGNet paper
[4]. BatchNorm momentum is 0.1.

Training uses AdamW (learning rate 0.001, weight decay 0.0001) with batches of
64 for up to 500 epochs. Early stopping waits 75 epochs for validation
accuracy to improve. The first 20 epochs can't be chosen as the final
checkpoint, and training always runs for at least 100 epochs, so the choice
made on a 48-trial validation set isn't driven by the noisy early epochs. The
best checkpoint is restored before testing.

The input first goes through exponential moving standardization [5]: each
continuous run is standardized sample by sample with a running mean and
variance, after band-pass filtering and before the trials are cut out
(`factor_new = 0.001`, initialized from the first 1,000 samples,
`eps = 0.0001`, in microvolts).

### 4.4 Metrics

Test accuracy and macro-F1 are the main metrics; chance accuracy is 0.25.
Per-class F1 and confusion matrices are reported as well. An EEGNet subject
score is the mean over its three seeds, and its spread is the sample standard
deviation over those seeds. Means and standard deviations across subjects also
use the sample standard deviation.

The models are compared in pairs: Tangent space against CSP + LDA,
Tangent space against EEGNet, and EEGNet against CSP + LDA. Each pair is
tested with a two-sided Wilcoxon signed-rank test on the nine paired subject
accuracies (EEGNet as its seed mean), with an exact p-value. The three p-values are corrected with the Holm method.

## 5. Results

### 5.1 Overall

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| CSP + LDA | 0.606 +/- 0.147 | 0.575 +/- 0.169 |
| Tangent space | **0.670 +/- 0.118** | **0.660 +/- 0.122** |
| EEGNet (mean over 3 seeds) | 0.546 +/- 0.196 | 0.538 +/- 0.201 |

| Comparison | Mean accuracy difference | Subjects higher / tied / lower | W | p | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tangent space vs CSP + LDA | +0.064 | 7 / 0 / 2 | 5 | 0.039 | 0.078 |
| Tangent space vs EEGNet | +0.124 | 7 / 0 / 2 | 3 | 0.020 | 0.059 |
| EEGNet vs CSP + LDA | -0.060 | 2 / 1 / 6 | 7 | 0.148 | 0.148 |

Tangent space was ahead of CSP + LDA by 0.064 in accuracy (0.085 in
macro-F1) and of EEGNet by 0.124 (0.122 in macro-F1), each on seven of nine
subjects. Both raw p-values are below 0.05, but after Holm correction they are
0.078 and 0.059. EEGNet was 0.060 behind CSP + LDA in accuracy and 0.037 in
macro-F1. It was ahead on subject 3 (+0.116) and, barely, on subject 8
(+0.002), and on subject 5 both models got exactly 0.323. With nine subjects
these tests have little power: the ranking is consistent across most
subjects, but none of the differences clears the corrected 0.05 threshold,
and none of the tests shows that two models are equal either.

![Subject-wise held-out accuracy comparison of the three models](results/comparison/accuracy_comparison.png)

The full comparison tables are in
[`results/comparison/model_comparison.md`](results/comparison/model_comparison.md).

### 5.2 Per Subject

| Subject | CSP + LDA test acc | Tangent space test acc | EEGNet test acc | EEGNet best val acc | EEGNet final train acc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.740 | 0.816 | 0.661 +/- 0.037 | 0.722 | 0.922 |
| 2 | 0.528 | 0.562 | 0.292 +/- 0.014 | 0.375 | 0.714 |
| 3 | 0.715 | 0.823 | 0.831 +/- 0.005 | 0.778 | 0.974 |
| 4 | 0.639 | 0.642 | 0.435 +/- 0.030 | 0.514 | 0.882 |
| 5 | 0.323 | 0.490 | 0.323 +/- 0.094 | 0.444 | 0.747 |
| 6 | 0.486 | 0.559 | 0.392 +/- 0.022 | 0.438 | 0.808 |
| 7 | 0.545 | 0.684 | 0.534 +/- 0.081 | 0.625 | 0.915 |
| 8 | 0.705 | 0.688 | 0.707 +/- 0.017 | 0.750 | 0.932 |
| 9 | 0.771 | 0.764 | 0.738 +/- 0.039 | 0.812 | 0.944 |

Subjects differ far more than seeds do. Test accuracy ranges from 0.323 to
0.771 for CSP + LDA, from 0.490 to 0.823 for tangent space, and from 0.292 to
0.831 for EEGNet. Tangent space gains most over CSP + LDA on subjects 5
(+0.167), 7 (+0.139), and 3 (+0.108), and is slightly behind on subjects 8 and
9 (by 0.017 and 0.007). On subjects 2 and 6, where EEGNet is far behind,
tangent space is the best of the three, and on subject 4 it is level with
CSP + LDA. For seven subjects, EEGNet's spread over seeds is 0.039 or less
(0.081 for subject 7 and 0.094 for subject 5), and its mean accuracy over
subjects is 0.545, 0.536, and 0.557 for the three seeds.

### 5.3 Cross-Session Gap for CSP + LDA

To see how much CSP + LDA loses between sessions, its five-fold
cross-validation accuracy within `0train` was compared with its test accuracy
on `1test`. The gap (cross-validation minus test) averaged
**+0.054 +/- 0.116**. Subject 7 had the largest gap: 0.806 in
cross-validation against 0.545 on the test session (+0.261). Subject 3 also
dropped, from 0.844 to 0.715 (+0.128). Subjects 5 and 6 were already weak
within the training session, so their low test scores come from poor class
separation with these features rather than only from the change of session.
Tangent space reaches 0.490 on subject 5 and 0.559 on subject 6, so CSP's
features miss part of what separates the classes for these subjects.

![CSP + LDA cross-session diagnostic](results/csp_lda/cross_session_gap.png)

### 5.4 Per Class

| Class | CSP + LDA mean F1 | Tangent space mean F1 | EEGNet mean F1 |
| --- | ---: | ---: | ---: |
| Left hand | 0.500 | 0.613 | 0.575 |
| Right hand | 0.606 | 0.667 | 0.580 |
| Feet | 0.594 | 0.668 | 0.452 |
| Tongue | 0.601 | 0.694 | 0.544 |

Per-class F1 is averaged over subjects (for EEGNet, over seeds first).
Tangent space has the highest F1 for every class. Feet and tongue are the pair
CSP + LDA and EEGNet confuse most: CSP + LDA labels 25% of feet trials as
tongue and EEGNet 28%, against 15% for tangent space. Feet recall is 75% for
tangent space, 67% for CSP + LDA, and only 42% for EEGNet, the lowest recall
of any class for any model. EEGNet's feet errors are also spread more widely:
it puts 14% and 15% of feet trials into the two hand classes, where CSP + LDA
puts 4% into each and tangent space 6% and 5%. Left-hand trials are recognized
equally well by tangent space and EEGNet (58%) and worse by CSP + LDA (48%).
For tangent space, the largest remaining confusions are tongue labeled as feet
(19%) and left hand labeled as right hand (17%).

![Pooled confusion matrices of the three models](results/comparison/confusion_comparison.png)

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

### 5.6 Mu and Beta Power During Imagery

Motor imagery changes the power of the mu (8-12 Hz) and beta (13-30 Hz)
rhythms over the sensorimotor cortex. A drop in power is called event-related
desynchronization (ERD), and a rise event-related synchronization (ERS) [7].
To see these changes here, both sessions of every subject were filtered at
1-45 Hz (wider than the 8-32 Hz the models use), and power was computed with
Morlet wavelets and averaged over the 72 trials of each class. Power is given
as percent change from a baseline 1.5 to 0.5 s before the cue, averaged from
0.5 to 4 s after the cue.

![Mu and beta power change from baseline, averaged over subjects and sessions](results/erd/figures/scalp_maps.png)

During hand imagery, mu power drops most just behind C3 and C4, on the side
opposite the hand: -13.5% at CP4 against -6.8% at CP3 for the left hand, and
-9.7% at CP3 against -5.2% at CP4 for the right hand. Beta power drops by
6-10% at C3 and C4 for both hands. Feet and tongue imagery do the opposite in
the mu band: power over the hand areas rises (+13.1% and +24.1% at C3), as
Pfurtscheller et al. reported for these tasks [8]. The feet and tongue mu maps
look alike, a rise almost everywhere that is larger for tongue, which fits
feet and tongue being the pair the models confuse most (Section 5.4).

![Mu power drop during hand imagery against test accuracy, one point per subject and model](results/erd/figures/erd_vs_accuracy.png)

The averages hide large differences between subjects. For each subject, the
hand-imagery mu drop is taken on the side opposite the hand (C4 for left hand,
C3 for right hand) and averaged over both hands and both sessions. It goes
from a 39.8% drop for subject 3 to a 25.4% rise for subject 2. The four
subjects all three models decode best are 1, 3, 8, and 9, and the three they
decode worst are 2, 5, and 6. Subjects 1, 3, and 9 have drops of 10-40%,
while subjects 2, 5, and 6 have almost none (1.4% for subject 5) or a rise
(subjects 2 and 6). Subject 8 doesn't fit: its mu power falls at C4 for both
hands and rises at C3 during right-hand imagery, so its number comes out near
zero (a 3.6% rise) even though all three models reach 0.69-0.71 on it. A clear
mu drop goes with good decoding here, but it isn't the only pattern the models
can use.

## 6. Interpretation

Tangent space is the strongest of the three models here. It is ahead of
CSP + LDA by 0.064 and of EEGNet by 0.124 in mean accuracy, on seven of nine
subjects in each case, and it has the highest F1 for every class. After
correcting for three comparisons, neither lead is below p = 0.05 (0.078 and
0.059), so the ranking is consistent but not established with nine subjects.
EEGNet's deficit against CSP + LDA (0.060, p = 0.148) is the least certain of
the three.

EEGNet's shortfall isn't spread evenly. It is within 0.08 of CSP + LDA or
ahead on six subjects, with a clear gain on subject 3 (+0.116), and 0.09 to
0.24 behind on subjects 2, 4, and 6. On those subjects it fails to generalize
even within the training session (Section 5.5), while tangent space reaches
0.562, 0.642, and 0.559.

The ordering fits an explanation based on the amount of training data. Tangent
space assumes the class information is in the spatial covariance of the
band-passed signal and only has to learn a linear classifier on top of it.
CSP + LDA starts from the same covariance information but keeps only the
log-variance of 8 spatial filters. EEGNet has to learn its filters from 240
trials (60 per class). This project doesn't test the explanation directly, and
the two classical models also train on 48 more trials than EEGNet, which keeps
one run for validation. The MOABB benchmark [6] points the same way for deep
models: with its published settings, EEGNet also scored below CSP + LDA on
this dataset (0.605 against 0.660 four-class accuracy, under within-session
cross-validation), and deep models there generally needed more than 150 trials
per class.

Differences between subjects (a standard deviation of 0.12-0.20 across
subjects) are much larger than differences between EEGNet seeds (mostly under
0.04), which is why the per-subject tables say more than the averages.

## 7. Limitations

- One dataset with nine subjects. The results may not carry over to other
  recording setups, paradigms, or populations.
- Only within-subject evaluation; transfer to new subjects or datasets isn't
  tested.
- No hyperparameter search for any model, and EEGNet's seed variance comes
  from just three seeds.
- EEGNet trains on 240 trials and picks its checkpoint on 48, while the two
  classical models train on all 288. One validation trial changes accuracy by
  0.021, so EEGNet's checkpoint selection is noisy.
- The model inputs aren't identical: EEGNet gets exponential moving
  standardization on top of the shared preprocessing, and the classical models
  don't.
- Three paired tests on nine subjects have little power, and there are no
  confidence intervals.
- The EOG channels are left out, but there is no ICA or other artifact
  removal.
- The per-subject mu drop uses fixed 8-12 Hz limits and only C3 and C4, so it
  misses subject-specific frequencies and patterns like subject 8's.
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
python scripts/run_tangent_space.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/plot_eegnet.py
python scripts/compare_models.py
python scripts/analyze_erd.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/plot_erd.py
```

`run_eegnet.py` trains every subject with seeds 42, 43, and 44 (27 runs) and
only writes numbers. `plot_eegnet.py` draws the EEGNet figures into
`results/eegnet/figures/`, and `compare_models.py` writes the three-model
comparison to `results/comparison/`. `analyze_erd.py` writes the band-power
changes to `results/erd/`, and `plot_erd.py` draws the ERD figures from them
into `results/erd/figures/`. Colors, figure sizes, and resolution are set in
[`configs/figures.yaml`](configs/figures.yaml).

The first data command downloads the dataset through MOABB/MNE into `data/`.
Raw EEG, cached arrays, and model weights are not in Git; the summaries,
predictions, metrics, and figures under `results/` are, so the results can be
checked without retraining. The main machine-readable files are:

- [`results/csp_lda/summary.json`](results/csp_lda/summary.json)
- [`results/csp_lda/cross_session_analysis.json`](results/csp_lda/cross_session_analysis.json)
- [`results/tangent_space/summary.json`](results/tangent_space/summary.json)
- [`results/eegnet/summary.json`](results/eegnet/summary.json)
- [`results/comparison/model_comparison.json`](results/comparison/model_comparison.json)
- [`results/erd/band_erd.csv`](results/erd/band_erd.csv)
- [`results/erd/subject_erd.csv`](results/erd/subject_erd.csv)

## 9. Conclusion

On this cross-session benchmark, the Riemannian tangent-space pipeline reached
the highest mean accuracy (0.670), ahead of CSP + LDA (0.606) and EEGNet
(0.546, averaged over three seeds), and it was ahead of each on seven of nine
subjects. After correcting for three comparisons, none of the differences is
below p = 0.05, so with nine subjects the ranking is consistent rather than
established. EEGNet is close to CSP + LDA, or better, on most subjects and
falls well behind on subjects 2, 4, and 6, where it doesn't generalize beyond
its 240 training trials. Looking only at the averages would miss most of this.

## References

1. Tangermann, M. et al. "Review of the BCI Competition IV." *Frontiers in
   Neuroscience* 6, 55 (2012).
   https://doi.org/10.3389/fnins.2012.00055
2. Ramoser, H., Müller-Gerking, J., and Pfurtscheller, G. "Optimal spatial
   filtering of single trial EEG during imagined hand movement." *IEEE
   Transactions on Rehabilitation Engineering* 8(4), 441-446 (2000).
   https://doi.org/10.1109/86.895946
3. Barachant, A., Bonnet, S., Congedo, M., and Jutten, C. "Multiclass
   brain-computer interface classification by Riemannian geometry." *IEEE
   Transactions on Biomedical Engineering* 59(4), 920-928 (2012).
   https://doi.org/10.1109/TBME.2011.2172210
4. Lawhern, V. J. et al. "EEGNet: a compact convolutional neural network for
   EEG-based brain-computer interfaces." *Journal of Neural Engineering* 15(5),
   056013 (2018). https://doi.org/10.1088/1741-2552/aace8c
5. Schirrmeister, R. T. et al. "Deep learning with convolutional neural
   networks for EEG decoding and visualization." *Human Brain Mapping* 38(11),
   5391-5420 (2017). https://doi.org/10.1002/hbm.23730
6. Chevallier, S. et al. "The largest EEG-based BCI reproducibility study for
   open science: the MOABB benchmark." arXiv:2404.15319 (2024).
   https://arxiv.org/abs/2404.15319
7. Pfurtscheller, G. and Lopes da Silva, F. H. "Event-related EEG/MEG
   synchronization and desynchronization: basic principles." *Clinical
   Neurophysiology* 110(11), 1842-1857 (1999).
   https://doi.org/10.1016/S1388-2457(99)00141-8
8. Pfurtscheller, G., Brunner, C., Schlögl, A., and Lopes da Silva, F. H. "Mu
   rhythm (de)synchronization and EEG single-trial classification of different
   motor imagery tasks." *NeuroImage* 31(1), 153-159 (2006).
   https://doi.org/10.1016/j.neuroimage.2005.12.003
