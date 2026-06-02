# BNCI2014_001 (BCI Competition IV-2a) - Data Validation Summary

- Generated: 2026-06-02 03:37:59 UTC
- Dataset code: `BNCI2014-001`
- MI classes (event_id): `{'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}`
- Epoch interval (s): `[2, 6]`
- Dataset cache: `D:\BCI\EEG Decoding\data\MNE-bnci-data`

## Validation checks

| Check | Observed | Expected | Result |
| --- | --- | --- | --- |
| n_subjects | 9 | 9 | PASS |
| subject 1: n_sessions | 2 | 2 | PASS |
| subject 1: EEG channels | 22 | 22 | PASS |
| subject 1: sfreq | 250.0 | 250.0 | PASS |
| subject 1: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 2: n_sessions | 2 | 2 | PASS |
| subject 2: EEG channels | 22 | 22 | PASS |
| subject 2: sfreq | 250.0 | 250.0 | PASS |
| subject 2: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 3: n_sessions | 2 | 2 | PASS |
| subject 3: EEG channels | 22 | 22 | PASS |
| subject 3: sfreq | 250.0 | 250.0 | PASS |
| subject 3: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 4: n_sessions | 2 | 2 | PASS |
| subject 4: EEG channels | 22 | 22 | PASS |
| subject 4: sfreq | 250.0 | 250.0 | PASS |
| subject 4: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 5: n_sessions | 2 | 2 | PASS |
| subject 5: EEG channels | 22 | 22 | PASS |
| subject 5: sfreq | 250.0 | 250.0 | PASS |
| subject 5: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 6: n_sessions | 2 | 2 | PASS |
| subject 6: EEG channels | 22 | 22 | PASS |
| subject 6: sfreq | 250.0 | 250.0 | PASS |
| subject 6: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 7: n_sessions | 2 | 2 | PASS |
| subject 7: EEG channels | 22 | 22 | PASS |
| subject 7: sfreq | 250.0 | 250.0 | PASS |
| subject 7: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 8: n_sessions | 2 | 2 | PASS |
| subject 8: EEG channels | 22 | 22 | PASS |
| subject 8: sfreq | 250.0 | 250.0 | PASS |
| subject 8: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |
| subject 9: n_sessions | 2 | 2 | PASS |
| subject 9: EEG channels | 22 | 22 | PASS |
| subject 9: sfreq | 250.0 | 250.0 | PASS |
| subject 9: classes | ['feet', 'left_hand', 'right_hand', 'tongue'] | ['feet', 'left_hand', 'right_hand', 'tongue'] | PASS |

## Per-subject details

### Subject 1

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['tongue', 'feet', 'right_hand', 'left_hand', 'left_hand']

![Subject 1 sample epoch + PSD](figures/subject_01.png)

### Subject 2

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['left_hand', 'right_hand', 'right_hand', 'left_hand', 'right_hand']

![Subject 2 sample epoch + PSD](figures/subject_02.png)

### Subject 3

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['left_hand', 'right_hand', 'right_hand', 'left_hand', 'right_hand']

![Subject 3 sample epoch + PSD](figures/subject_03.png)

### Subject 4

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['tongue', 'tongue', 'left_hand', 'tongue', 'left_hand']

![Subject 4 sample epoch + PSD](figures/subject_04.png)

### Subject 5

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['left_hand', 'right_hand', 'right_hand', 'left_hand', 'right_hand']

![Subject 5 sample epoch + PSD](figures/subject_05.png)

### Subject 6

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['tongue', 'right_hand', 'right_hand', 'left_hand', 'tongue']

![Subject 6 sample epoch + PSD](figures/subject_06.png)

### Subject 7

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['left_hand', 'right_hand', 'right_hand', 'left_hand', 'right_hand']

![Subject 7 sample epoch + PSD](figures/subject_07.png)

### Subject 8

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['left_hand', 'right_hand', 'right_hand', 'left_hand', 'right_hand']

![Subject 8 sample epoch + PSD](figures/subject_08.png)

### Subject 9

- Sessions: ['0train', '1test'] (runs/session: {'0train': 6, '1test': 6})
- Channels: 26 total = 22 EEG + 3 EOG
- Sampling rate: 250.0 Hz
- Epochs (X): 576 trials, shape (channels, times) = [22, 1001] @ 250.0 Hz, window [2.0, 6.0] s
- Trials per class: {'feet': 144, 'left_hand': 144, 'right_hand': 144, 'tongue': 144}
- Trials per session/class: {'0train': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}, '1test': {'feet': 72, 'left_hand': 72, 'right_hand': 72, 'tongue': 72}}
- Sample labels (first 5): ['tongue', 'right_hand', 'right_hand', 'left_hand', 'tongue']

![Subject 9 sample epoch + PSD](figures/subject_09.png)

## Environment

- Python 3.11.15
- MOABB 1.5.0, MNE 1.12.1, NumPy 2.4.6
