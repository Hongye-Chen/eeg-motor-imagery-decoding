# BNCI2014_001 - Preprocessing Summary (model-ready epochs)

- Generated: 2026-06-26 08:16:50 UTC
- Workflow: `eeg_bci.preprocessing` (config `configs/preprocessing.yaml`)
- Channels: 22 EEG | Band-pass: 8.0-32.0 Hz | Window: [2.0, 6.0] s | Classes: 4
- Label map (name -> code): `{'left_hand': 0, 'right_hand': 1, 'feet': 2, 'tongue': 3}`
- Cross-session split: `0train -> 1test` | Seed: 42
- Cache: `D:\BCI\EEG Decoding\data\MNE-bnci-data`

| Subject | X (trials, ch, times) | y | Train (0train) | Test (1test) | Trials/class |
| --- | --- | --- | --- | --- | --- |
| 1 | (576, 22, 1001) | (576,) | (288, 22, 1001) | (288, 22, 1001) | {'left_hand': 144, 'right_hand': 144, 'feet': 144, 'tongue': 144} |

## Per-subject session / class balance

- Subject 1: {'0train': {'left_hand': 72, 'right_hand': 72, 'feet': 72, 'tongue': 72}, '1test': {'left_hand': 72, 'right_hand': 72, 'feet': 72, 'tongue': 72}}

## Notes

- Only fixed per-trial transforms are applied (EEG pick, band-pass, epoch, label map);
  nothing is fitted on data, so this stage introduces no train/test leakage.
- Session labels are preserved; the `0train -> 1test` split is pure indexing.
- Model-ready arrays are not committed to Git; regenerate them with this workflow.
