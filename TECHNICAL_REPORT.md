# Motor Imagery EEG Decoding and Cross-Session Generalization

## Abstract

This project evaluates classical and deep-learning approaches to four-class
motor imagery decoding on the public BCI Competition IV-2a dataset
(`BNCI2014_001`). Each of the nine subjects is modeled independently: the first
recording session is used for training and the second is held out for testing.
The primary comparison uses identical EEG channels, frequency range, epoch
window, class mapping, subject set, random seed, and test metrics for CSP + LDA
and EEGNet.

CSP + LDA achieved mean held-out accuracy of **0.606 +/- 0.147** and macro-F1
of **0.575 +/- 0.169** across subjects. EEGNet achieved **0.547 +/- 0.224**
accuracy and **0.537 +/- 0.237** macro-F1. The classical model was higher on
average and won seven of nine subject-level accuracy comparisons, but the
results were strongly subject dependent. Error analysis separated cases that
were difficult for both models from an EEGNet-specific failure on subject 7.
An additional CSP + LDA sensitivity analysis suggested a modest benefit from
excluding the first 0.5 seconds after the cue, but that observation is
post-hoc and is not treated as a validated replacement for the main protocol.

This is an offline evaluation on a public dataset. It does not demonstrate an
online, real-time, clinical, or subject-independent BCI.

## 1. Objective

Motor imagery EEG varies across people and recording sessions. A useful
decoding benchmark therefore needs to report more than one average score. This
project was designed to:

1. build a leakage-controlled EEG preprocessing and evaluation workflow;
2. establish a strong classical CSP + LDA baseline;
3. compare it with a compact EEGNet model under a matched test protocol;
4. quantify subject-level cross-session behavior;
5. inspect class confusions and model-specific failures; and
6. test whether basic time-window or frequency-band choices materially change
   the classical baseline.

The analysis focuses on cross-session generalization, subject variability, and
reproducible evaluation.

## 2. Dataset

The dataset is
[BCI Competition IV-2a / BNCI2014_001](https://www.bbci.de/competition/iv/)
[1], a four-class motor imagery benchmark with:

- 9 subjects;
- 2 sessions per subject (`0train` and `1test`);
- 6 runs per session;
- 22 EEG channels sampled at 250 Hz;
- 4 classes: left hand, right hand, both feet, and tongue; and
- 72 trials per class in each session.

Each subject contributes 576 balanced trials: 288 in the training session and
288 in the held-out test session. Across all subjects, the evaluation therefore
contains 2,592 held-out test trials. The project uses the 22 EEG channels only;
EOG channels are excluded from model input.

Dataset structure and class balance were checked for all nine subjects. The
validation artifacts are available in
[`results/data_validation/`](results/data_validation/).

## 3. Experimental Protocol

### 3.1 Preprocessing

The frozen main configuration is stored in
[`configs/preprocessing.yaml`](configs/preprocessing.yaml).

| Setting | Main protocol |
| --- | --- |
| Input channels | 22 EEG channels; EOG excluded |
| Sampling rate | 250 Hz; no resampling |
| Band-pass | 8-32 Hz |
| Dataset epoch interval | 2.0-6.0 s, corresponding to the full 0-4 s imagery interval after the cue |
| Samples per epoch | 1,001 |
| Class mapping | left hand = 0, right hand = 1, feet = 2, tongue = 3 |
| Evaluation split | train on `0train`, test on `1test` |
| Random seed | 42 |

MOABB [4] loads and filters the recordings, after which the project preserves the
session labels and performs the split by indexing. The fixed channel
selection, filtering, epoch extraction, and label mapping do not estimate
statistics from multiple trials.

### 3.2 Leakage Controls

The held-out `1test` session is not used to fit either model.

- CSP and LDA are fit only on `0train`.
- The CSP diagnostic uses five-fold stratified cross-validation entirely
  within `0train`.
- EEGNet takes a stratified 20% validation split from `0train`, leaving 230
  optimization trials and 58 validation trials per subject.
- EEGNet channel-wise standardization statistics are computed from those 230
  optimization trials and then applied unchanged to validation and test data.
- EEGNet early stopping and checkpoint selection use validation accuracy only.

## 4. Models

### 4.1 CSP + LDA

The classical pipeline applies Common Spatial Patterns [2] followed by Linear
Discriminant Analysis:

- CSP components: 8;
- covariance regularization: none;
- CSP features: log variance;
- LDA solver: SVD; and
- no hyperparameter search.

CSP and LDA are wrapped in one scikit-learn pipeline, so every fitted operation
in both the diagnostic cross-validation and final model is restricted to its
training data.

### 4.2 EEGNet

The deep-learning baseline uses braindecode's EEGNet implementation [3] with:

- `F1 = 8`, `D = 2`, `F2 = 16`;
- temporal kernel length 64;
- dropout probability 0.25;
- AdamW, learning rate 0.001, weight decay 0.0001;
- batch size 64;
- maximum 500 epochs; and
- early-stopping patience 75 on validation accuracy.

Best-validation weights are restored before test prediction. The architecture
and training settings were fixed for the benchmark rather than tuned per
subject.

### 4.3 Metrics

The headline metrics are held-out test-session accuracy and macro-F1. Per-class
F1 and confusion matrices use the fixed four-class label order. Chance accuracy
is 0.25.

Means and standard deviations below are computed across the nine subjects;
the reported standard deviation is the sample standard deviation (`ddof = 1`).
These descriptive statistics are not confidence intervals or significance
tests.

## 5. Results

### 5.1 Aggregate Model Comparison

| Model | Test accuracy | Test macro-F1 | Subjects higher by accuracy |
| --- | ---: | ---: | ---: |
| CSP + LDA | **0.606 +/- 0.147** | **0.575 +/- 0.169** | 7/9 |
| EEGNet | 0.547 +/- 0.224 | 0.537 +/- 0.237 | 2/9 |

The mean EEGNet-minus-CSP difference was **-0.058 accuracy** and **-0.038
macro-F1**. EEGNet was higher on subjects 3 and 9; the difference on subject 9
was only +0.003 accuracy. Subjects 1, 8, and 9 were near-ties under the
predefined absolute accuracy-difference threshold of 0.02.

![Subject-wise held-out accuracy comparison](results/comparison/accuracy_comparison.png)

The aggregate result favors CSP + LDA for this fixed, small-sample,
cross-session setup. It does not establish that one model family is universally
better.

### 5.2 Subject-Level Results

| Subject | CSP test acc | EEGNet test acc | EEGNet - CSP | EEGNet final train acc | EEGNet best val acc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.740 | 0.722 | -0.017 | 0.996 | 0.828 |
| 2 | 0.528 | 0.420 | -0.108 | 0.974 | 0.638 |
| 3 | 0.715 | 0.868 | +0.153 | 0.996 | 0.966 |
| 4 | 0.639 | 0.465 | -0.174 | 0.991 | 0.586 |
| 5 | 0.323 | 0.288 | -0.035 | 0.939 | 0.397 |
| 6 | 0.486 | 0.455 | -0.031 | 0.974 | 0.603 |
| 7 | 0.545 | 0.236 | -0.309 | 0.952 | 0.328 |
| 8 | 0.705 | 0.698 | -0.007 | 1.000 | 0.879 |
| 9 | 0.771 | 0.774 | +0.003 | 1.000 | 0.879 |

`EEGNet final train acc` is the last recorded training-trajectory accuracy
before best-weight restoration. It is included only as an overfitting
diagnostic. `EEGNet best val acc` is the peak accuracy used to select the
restored checkpoint, and neither column is a substitute for held-out test
performance.

Between-subject variation is substantial. CSP + LDA ranges from 0.323 to 0.771
test accuracy; EEGNet ranges from 0.236 to 0.868. Reporting only the across-
subject mean would conceal both strong transfer and near-chance failures.

### 5.3 Cross-Session Diagnostic

For CSP + LDA, a diagnostic generalization gap was defined as:

`training-session five-fold CV accuracy - held-out test-session accuracy`

The mean gap was **+0.054 +/- 0.116**. Subject 7 had the largest positive gap:
0.806 training-session CV accuracy versus 0.545 held-out accuracy, a gap of
+0.261. Subject 3 also showed a positive shift (0.844 to 0.715, gap +0.128).
Subjects 5 and 6 were weak even within the training session, which points to
poor separability under this feature setup rather than a test-session drop
alone.

![CSP + LDA cross-session diagnostic](results/csp_lda/cross_session_gap.png)

This gap is a diagnostic proxy, not a direct estimate of a causal session
effect: the cross-validation models and the final held-out model use different
training subsets, and negative gaps can arise from sampling or session-specific
difficulty.

### 5.4 Error and Confusion Analysis

Subject 5 was difficult for both models (CSP + LDA 0.323; EEGNet 0.288).
Subject 7 was different: CSP + LDA remained above chance at 0.545, whereas
EEGNet reached 0.236.

Across all 2,592 held-out trials:

- the two models made the same prediction on 47.6% of trials;
- both were correct on 38.2%;
- both were wrong on 22.9%;
- only CSP + LDA was correct on 22.4%; and
- only EEGNet was correct on 16.6%.

The asymmetric correct-only rates confirm that the models do not fail in
identical ways.

| Class | CSP mean F1 | EEGNet mean F1 | EEGNet - CSP |
| --- | ---: | ---: | ---: |
| Left hand | 0.500 | 0.606 | +0.106 |
| Right hand | 0.606 | 0.519 | -0.087 |
| Feet | 0.594 | 0.514 | -0.080 |
| Tongue | 0.601 | 0.510 | -0.091 |

The most frequent pooled bidirectional confusion was feet versus tongue for
both models: 302 CSP + LDA errors and 257 EEGNet errors. Errors also
concentrated around the left/right-hand pair.

![CSP + LDA pooled confusion matrix](results/error_analysis/pooled_confusion_csp_lda.png)

![EEGNet pooled confusion matrix](results/error_analysis/pooled_confusion_eegnet.png)

### 5.5 Subject 7 EEGNet Case Study

Subject 7 is the clearest model-specific failure in this run:

- CSP + LDA: 0.545 accuracy, 0.468 macro-F1;
- EEGNet: 0.236 accuracy, 0.181 macro-F1;
- EEGNet right-hand F1: 0.027;
- EEGNet tongue F1: 0.088; and
- EEGNet best validation accuracy: 0.328 at epoch 1.

EEGNet ran for 76 epochs. Its last recorded training accuracy reached 0.952
while final validation accuracy fell to 0.276. The best-validation checkpoint
still produced near-chance held-out performance. Together with subject 7's
large CSP cross-session gap, this supports a cautious diagnosis of
small-sample overfitting plus difficult session transfer under the fixed
EEGNet setup. It does not establish a cause in the participant or show that
EEGNet must fail on this subject under every possible protocol.

![Subject 7 model confusions](results/error_analysis/s7_confusion_side_by_side.png)

![Subject 7 EEGNet training curve](results/error_analysis/s7_eegnet_training_curve.png)

## 6. Exploratory Signal-Processing Sensitivity

The sensitivity analysis reused CSP + LDA, all nine subjects, and the same
`0train -> 1test` split. One factor was changed at a time.

| Condition | Mean accuracy | Mean macro-F1 | Accuracy change | Subjects improved |
| --- | ---: | ---: | ---: | ---: |
| Full 0-4.0 s, 8-32 Hz reference | 0.606 | 0.575 | +0.000 | - |
| 0.5-2.5 s, 8-32 Hz | 0.629 | 0.611 | +0.023 | 6/9 |
| 0.5-4.0 s, 8-32 Hz | **0.638** | **0.614** | +0.032 | 8/9 |
| 1.0-4.0 s, 8-32 Hz | 0.615 | 0.587 | +0.009 | 5/9 |
| Full window, 8-12 Hz | 0.517 | 0.484 | -0.089 | 1/9 |
| Full window, 13-30 Hz | 0.588 | 0.570 | -0.017 | 3/9 |
| Full window, 8-30 Hz | 0.606 | 0.578 | +0.001 | 3/9 |

Excluding the first 0.5 seconds after the cue produced a modest descriptive
improvement, while narrowing the frequency band did not produce a consistent
overall gain.

![CSP + LDA time-window sensitivity](results/sensitivity/time_window_comparison.png)

![CSP + LDA frequency-band sensitivity](results/sensitivity/frequency_band_comparison.png)

All conditions were inspected on the same held-out test session. Selecting the
highest one after observing those results introduces test-set selection bias.
This post-hoc result is exploratory and does not replace the main benchmark.

## 7. Main Interpretation

Three conclusions are supported by the evidence:

1. **The classical baseline is stronger on average under the fixed protocol.**
   CSP + LDA has a 0.058 mean accuracy advantage and lower between-subject
   variability than EEGNet.
2. **Model behavior is subject dependent.** EEGNet clearly improves subject 3,
   nearly ties several subjects, and fails sharply on subject 7. A single mean
   cannot describe those cases.
3. **Failure mechanisms should not be collapsed into one label.** Subject 5 is
   weak for both methods, while subject 7 combines a session-shift signal with
   an EEGNet-specific overfitting trajectory.

These findings highlight the value of subject-wise, cross-session reporting and
failure analysis for small EEG datasets.

## 8. Limitations and Threats to Validity

- **One dataset and nine subjects.** The findings may not transfer to other
  acquisition systems, paradigms, or populations.
- **Within-subject evaluation only.** No unseen-subject or cross-dataset
  generalization is tested.
- **Single seed and fixed model settings.** EEGNet variance across
  initializations is not estimated, and neither model receives a nested
  hyperparameter search.
- **Small deep-learning training set.** Each EEGNet run uses 230 optimization
  trials and 58 validation trials, making model selection noisy.
- **Descriptive uncertainty only.** Across-subject standard deviations are
  reported, but no confidence intervals, permutation tests, or corrected
  paired hypothesis tests are used.
- **Post-hoc sensitivity analysis.** Alternative windows and bands are viewed
  on the held-out session, so the best observed condition is optimistic as a
  selection result.
- **Limited artifact handling.** The project excludes EOG from model input but
  does not add a custom ICA or artifact-rejection pipeline.
- **Offline scope.** There is no streaming inference, latency analysis,
  calibration session, user feedback, or clinical validation.
- **Hardware-dependent deep-learning reproducibility.** Seed controls and
  deterministic cuDNN settings are used where feasible, but exact GPU results
  can still vary across hardware and library builds.

## 9. Reproducibility

The project targets Python 3.11 in a conda environment named `BCI`.

```powershell
conda deactivate
conda create -n BCI python=3.11 -y
conda activate BCI
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

For a CPU-only installation, install the appropriate CPU PyTorch build instead.
`requirements.lock.txt` records the reference environment, while
`requirements.txt` provides less hardware-specific dependency constraints.

Run the main workflow from the repository root:

```powershell
python scripts/validate_dataset.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/preprocess_subject.py --subjects 1
python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/analyze_cross_session.py
python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9
python scripts/compare_models.py
python scripts/analyze_errors.py
```

The optional sensitivity analysis can then be run with:

```powershell
python scripts/analyze_sensitivity.py
```

The first data command downloads BNCI2014_001 through MOABB/MNE into the
project-relative `data/` cache. Raw EEG, cached arrays, and model weights are
excluded from Git. Small summaries, predictions, metrics, and figures under
`results/` are committed so the reported findings can be inspected without
rerunning training.

Key machine-readable sources are:

- [`results/csp_lda/summary.json`](results/csp_lda/summary.json)
- [`results/csp_lda/cross_session_analysis.json`](results/csp_lda/cross_session_analysis.json)
- [`results/eegnet/summary.json`](results/eegnet/summary.json)
- [`results/comparison/model_comparison.json`](results/comparison/model_comparison.json)
- [`results/error_analysis/error_analysis.json`](results/error_analysis/error_analysis.json)
- [`results/sensitivity/sensitivity_summary.json`](results/sensitivity/sensitivity_summary.json)

## 10. Future Work

The most defensible extensions are:

1. select time windows and frequency bands using training-session validation,
   then evaluate the frozen choice on an untouched session;
2. run predeclared multi-seed EEGNet experiments and quantify initialization
   variance before changing architecture or regularization;
3. add nested model selection and paired uncertainty estimates;
4. evaluate cross-subject transfer, adaptation, and calibration requirements;
5. compare explicit artifact-handling strategies under the same split; and
6. investigate online constraints only after the offline protocol is stable.

## 11. Conclusion

This project establishes a complete, leakage-controlled motor imagery decoding
benchmark from dataset validation through model comparison and error analysis.
Under the fixed subject-wise cross-session protocol, CSP + LDA is the stronger
average baseline, while EEGNet exposes both high-performing and severe
subject-specific outcomes. The central result is not only the aggregate score:
it is the evidence that cross-session stability, class confusion, model
selection behavior, and subject variability materially affect how EEG decoding
results should be interpreted.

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
4. Jayaram, V. and Barachant, A. "MOABB: trustworthy algorithm benchmarking for
   BCIs." *Journal of Neural Engineering* 15(6), 066011 (2018).
   https://doi.org/10.1088/1741-2552/aadea0
