# BNCI2014_001 - ERD/ERS

- Data: subjects 1, 2, 3, 4, 5, 6, 7, 8, 9 | sessions `0train`, `1test` | 22 EEG channels
- Times from trial start; cue at 2 s; dataset interval [2.0, 6.0] s
- Event codes: `{'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}`
- Filter: 1-45 Hz band-pass (fir, zero phase, firwin) on each continuous run, before epoching
- Epochs: -0.5 to 6.5 s around each trial start, no epoch baseline
- Time-frequency: Morlet, 4-40 Hz in 1 Hz steps, n_cycles = freqs / 2, zero_mean = True, power averaged over trials per class, decim = 10, cropped to 0-6 s
- Baseline: 0.5-1.5 s, `(power / baseline - 1) * 100`
- Bands: mu 8-12 Hz, beta 13-30 Hz
- Averaging window: 2.5-6 s

## Trial counts

| Subject | Session | left_hand | right_hand | feet | tongue |
| --- | --- | --- | --- | --- | --- |
| 01 | 0train | 72 | 72 | 72 | 72 |
| 01 | 1test | 72 | 72 | 72 | 72 |
| 02 | 0train | 72 | 72 | 72 | 72 |
| 02 | 1test | 72 | 72 | 72 | 72 |
| 03 | 0train | 72 | 72 | 72 | 72 |
| 03 | 1test | 72 | 72 | 72 | 72 |
| 04 | 0train | 72 | 72 | 72 | 72 |
| 04 | 1test | 72 | 72 | 72 | 72 |
| 05 | 0train | 72 | 72 | 72 | 72 |
| 05 | 1test | 72 | 72 | 72 | 72 |
| 06 | 0train | 72 | 72 | 72 | 72 |
| 06 | 1test | 72 | 72 | 72 | 72 |
| 07 | 0train | 72 | 72 | 72 | 72 |
| 07 | 1test | 72 | 72 | 72 | 72 |
| 08 | 0train | 72 | 72 | 72 | 72 |
| 08 | 1test | 72 | 72 | 72 | 72 |
| 09 | 0train | 72 | 72 | 72 | 72 |
| 09 | 1test | 72 | 72 | 72 | 72 |

## Per-subject ERD

| subject | hand_mu_erd_percent | hand_mu_erd_percent_0train | hand_mu_erd_percent_1test | session_pattern_correlation |
| --- | --- | --- | --- | --- |
| 01 | -10.49 | -7.81 | -13.16 | 0.815 |
| 02 | 25.41 | 29.04 | 21.77 | 0.677 |
| 03 | -39.75 | -32.76 | -46.74 | 0.848 |
| 04 | -3.97 | -4.13 | -3.80 | 0.771 |
| 05 | -1.36 | -0.38 | -2.33 | 0.097 |
| 06 | 8.23 | 5.75 | 10.70 | 0.853 |
| 07 | -19.89 | -27.97 | -11.82 | 0.522 |
| 08 | 3.62 | 4.78 | 2.45 | 0.831 |
| 09 | -25.67 | -18.16 | -33.19 | 0.801 |
