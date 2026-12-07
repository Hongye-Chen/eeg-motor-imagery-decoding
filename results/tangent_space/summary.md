# BNCI2014_001 - Tangent Space + Logistic Regression Baseline

- Model: TangentSpace+LR (covariance estimator=oas, tangent-space metric=riemann, LogisticRegression C=1.0, max_iter=1000, solver=lbfgs)
- Preprocessing: 22 EEG | 8.0-32.0 Hz | [2.0, 6.0] s | 4 classes
- Cross-session split: `0train -> 1test` | Seed: 42
- Label map (name -> code): `{'left_hand': 0, 'right_hand': 1, 'feet': 2, 'tongue': 3}`

| Subject | Test acc | Macro-F1 | Chance |
| --- | --- | --- | --- |
| 01 | 0.816 | 0.817 | 0.25 |
| 02 | 0.562 | 0.533 | 0.25 |
| 03 | 0.823 | 0.817 | 0.25 |
| 04 | 0.642 | 0.634 | 0.25 |
| 05 | 0.490 | 0.487 | 0.25 |
| 06 | 0.559 | 0.553 | 0.25 |
| 07 | 0.684 | 0.649 | 0.25 |
| 08 | 0.688 | 0.687 | 0.25 |
| 09 | 0.764 | 0.767 | 0.25 |
| **mean +/- std** | 0.670 +/- 0.118 | 0.660 +/- 0.122 | |
