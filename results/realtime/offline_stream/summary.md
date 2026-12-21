# BNCI2014_001 - Offline Stream Run

- Subjects: 1, 2, 3, 4, 5, 6, 7, 8, 9 | Models: csp_lda, tangent_space, eegnet | Window: 1.5 s | Chunk size: 5 samples
- Decisions every 25 samples from counter 999; imagery decisions: 0 < tau <= 4 s (40 per trial; fewer for a trial whose imagery starts before the first decision); accuracy = correct outputs / outputs given
- Calibration: whole `0train` recording, shared by all decoders | 0train choices with the val models (runs 0-4); 1test with the final models; EEGNet seed 42
- Bad channel: ratio outside [0.1, 5] for 50 decisions; skipped if flagged or more than 3 channels are bad
- Chosen: m_eeg = 3, m_eog = 4 | beta: csp_lda 0.2, tangent_space 0.2, eegnet 0.2

## Artifact thresholds (`0train`, trial-level balanced accuracy, mean over subjects)

| m_eeg \ m_eog | 3 | 4 | 5 | 6 | 8 | 10 | inf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 0.586 | 0.594 | 0.587 | 0.581 | 0.554 | 0.537 | 0.530 |
| 4 | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.508 |
| 5 | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.502 |
| 6 | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.500 |
| 8 | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.500 |
| 10 | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.500 |
| inf | 0.584 | 0.584 | 0.578 | 0.572 | 0.543 | 0.520 | 0.500 |

## Smoothing (`0train` run 5, imagery-period accuracy, mean over subjects)

Rule: per decoder: the smallest beta whose imagery-period accuracy on 0train run 5 (val models, chosen thresholds), averaged over subjects, is within 0.01 of that decoder's best.

| Model | 1 | 0.5 | 0.3 | 0.2 | 0.1 | 0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| csp_lda | 0.483 | 0.478 | 0.478 | 0.477 | 0.468 | 0.444 |
| tangent_space | 0.460 | 0.460 | 0.458 | 0.453 | 0.448 | 0.428 |
| eegnet | 0.500 | 0.502 | 0.501 | 0.501 | 0.488 | 0.458 |

## `1test` imagery-period accuracy

| Subject | Model | Raw | Smoothed | Smoothed + skipped | Skipped (all) | Skipped (imagery) |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | csp_lda | 0.584 | 0.568 | 0.584 | 0.137 | 0.046 |
| 01 | tangent_space | 0.603 | 0.587 | 0.604 | 0.137 | 0.046 |
| 01 | eegnet | 0.585 | 0.568 | 0.580 | 0.137 | 0.046 |
| 02 | csp_lda | 0.369 | 0.356 | 0.365 | 0.166 | 0.077 |
| 02 | tangent_space | 0.399 | 0.399 | 0.405 | 0.166 | 0.077 |
| 02 | eegnet | 0.336 | 0.326 | 0.333 | 0.166 | 0.077 |
| 03 | csp_lda | 0.573 | 0.548 | 0.549 | 0.006 | 0.004 |
| 03 | tangent_space | 0.615 | 0.600 | 0.601 | 0.006 | 0.004 |
| 03 | eegnet | 0.626 | 0.615 | 0.615 | 0.006 | 0.004 |
| 04 | csp_lda | 0.418 | 0.411 | 0.413 | 0.210 | 0.019 |
| 04 | tangent_space | 0.459 | 0.460 | 0.462 | 0.210 | 0.019 |
| 04 | eegnet | 0.411 | 0.424 | 0.427 | 0.210 | 0.019 |
| 05 | csp_lda | 0.334 | 0.327 | 0.329 | 0.039 | 0.012 |
| 05 | tangent_space | 0.371 | 0.364 | 0.362 | 0.039 | 0.012 |
| 05 | eegnet | 0.415 | 0.408 | 0.408 | 0.039 | 0.012 |
| 06 | csp_lda | 0.410 | 0.406 | 0.407 | 0.023 | 0.002 |
| 06 | tangent_space | 0.387 | 0.386 | 0.387 | 0.023 | 0.002 |
| 06 | eegnet | 0.362 | 0.377 | 0.377 | 0.023 | 0.002 |
| 07 | csp_lda | 0.487 | 0.469 | 0.466 | 0.162 | 0.030 |
| 07 | tangent_space | 0.577 | 0.566 | 0.566 | 0.162 | 0.030 |
| 07 | eegnet | 0.565 | 0.561 | 0.565 | 0.162 | 0.030 |
| 08 | csp_lda | 0.547 | 0.545 | 0.547 | 0.105 | 0.012 |
| 08 | tangent_space | 0.565 | 0.549 | 0.552 | 0.105 | 0.012 |
| 08 | eegnet | 0.550 | 0.543 | 0.547 | 0.105 | 0.012 |
| 09 | csp_lda | 0.592 | 0.580 | 0.588 | 0.303 | 0.062 |
| 09 | tangent_space | 0.521 | 0.522 | 0.526 | 0.303 | 0.062 |
| 09 | eegnet | 0.515 | 0.511 | 0.518 | 0.303 | 0.062 |
| mean | csp_lda | 0.479 | 0.468 | 0.472 | 0.128 | 0.029 |
| mean | tangent_space | 0.500 | 0.492 | 0.496 | 0.128 | 0.029 |
| mean | eegnet | 0.485 | 0.481 | 0.485 | 0.128 | 0.029 |

## `1test` output switches and first stable correct decision

| Subject | Model | Switches raw | Switches smoothed + skipped | Stable tau raw (s) | Share raw | Stable tau smoothed + skipped (s) | Share smoothed + skipped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | csp_lda | 2.986 | 1.892 | 1.836 | 0.663 | 1.736 | 0.715 |
| 01 | tangent_space | 3.521 | 1.812 | 1.964 | 0.712 | 1.720 | 0.760 |
| 01 | eegnet | 4.226 | 2.049 | 2.088 | 0.649 | 1.720 | 0.733 |
| 02 | csp_lda | 3.611 | 2.056 | 2.168 | 0.521 | 2.078 | 0.493 |
| 02 | tangent_space | 5.122 | 2.260 | 3.100 | 0.497 | 2.370 | 0.507 |
| 02 | eegnet | 7.413 | 2.361 | 3.330 | 0.424 | 2.388 | 0.424 |
| 03 | csp_lda | 2.431 | 1.413 | 1.418 | 0.667 | 1.446 | 0.688 |
| 03 | tangent_space | 3.424 | 1.896 | 1.652 | 0.733 | 1.592 | 0.726 |
| 03 | eegnet | 3.312 | 1.635 | 1.748 | 0.747 | 1.546 | 0.792 |
| 04 | csp_lda | 4.267 | 2.083 | 2.726 | 0.444 | 1.920 | 0.503 |
| 04 | tangent_space | 5.587 | 2.587 | 3.008 | 0.462 | 2.072 | 0.483 |
| 04 | eegnet | 7.462 | 3.038 | 3.408 | 0.399 | 2.320 | 0.476 |
| 05 | csp_lda | 3.444 | 1.594 | 2.504 | 0.354 | 2.142 | 0.354 |
| 05 | tangent_space | 5.476 | 2.396 | 3.248 | 0.406 | 2.450 | 0.424 |
| 05 | eegnet | 6.701 | 2.663 | 2.928 | 0.465 | 2.068 | 0.497 |
| 06 | csp_lda | 4.045 | 2.167 | 2.628 | 0.413 | 1.940 | 0.465 |
| 06 | tangent_space | 5.583 | 2.646 | 3.200 | 0.427 | 2.402 | 0.431 |
| 06 | eegnet | 9.378 | 3.153 | 3.600 | 0.361 | 2.724 | 0.406 |
| 07 | csp_lda | 2.309 | 1.250 | 1.508 | 0.517 | 1.428 | 0.517 |
| 07 | tangent_space | 3.431 | 1.632 | 1.868 | 0.660 | 1.716 | 0.712 |
| 07 | eegnet | 4.601 | 2.069 | 2.480 | 0.642 | 1.706 | 0.715 |
| 08 | csp_lda | 3.562 | 2.118 | 1.998 | 0.562 | 1.784 | 0.663 |
| 08 | tangent_space | 3.618 | 1.729 | 1.972 | 0.632 | 1.684 | 0.670 |
| 08 | eegnet | 3.903 | 2.208 | 2.162 | 0.576 | 1.614 | 0.667 |
| 09 | csp_lda | 2.594 | 1.819 | 1.452 | 0.691 | 1.572 | 0.733 |
| 09 | tangent_space | 4.080 | 2.181 | 2.742 | 0.604 | 1.912 | 0.618 |
| 09 | eegnet | 4.198 | 2.441 | 1.956 | 0.587 | 1.892 | 0.642 |
| mean | csp_lda | 3.250 | 1.821 | 2.026 | 0.537 | 1.783 | 0.570 |
| mean | tangent_space | 4.427 | 2.127 | 2.528 | 0.570 | 1.991 | 0.592 |
| mean | eegnet | 5.688 | 2.402 | 2.633 | 0.539 | 1.998 | 0.595 |

## Artifacts (same for all decoders)

| Subject | Flagged decisions (all) | Flagged decisions (imagery) | 0train sensitivity | 0train specificity | 0train balanced | 1test sensitivity | 1test specificity | 1test balanced |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 0.137 | 0.046 | 0.733 | 0.791 | 0.762 | 0.857 | 0.769 | 0.813 |
| 02 | 0.166 | 0.077 | 0.278 | 0.770 | 0.524 | 0.800 | 0.795 | 0.798 |
| 03 | 0.006 | 0.004 | 0.167 | 0.981 | 0.574 | 0.133 | 1.000 | 0.567 |
| 04 | 0.210 | 0.019 | 0.346 | 0.924 | 0.635 | 0.283 | 0.908 | 0.596 |
| 05 | 0.039 | 0.012 | 0.308 | 0.878 | 0.593 | 0.333 | 0.949 | 0.641 |
| 06 | 0.023 | 0.002 | 0.043 | 0.991 | 0.517 | 0.027 | 1.000 | 0.514 |
| 07 | 0.162 | 0.030 | 0.176 | 0.871 | 0.524 | 0.455 | 0.866 | 0.660 |
| 08 | 0.105 | 0.012 | 0.167 | 0.932 | 0.549 | 0.176 | 0.904 | 0.540 |
| 09 | 0.303 | 0.062 | 0.471 | 0.857 | 0.664 | 0.583 | 0.568 | 0.576 |
| mean | 0.128 | 0.029 | 0.299 | 0.888 | 0.594 | 0.405 | 0.862 | 0.634 |

## Bad channels on the clean `1test` recording (same for all decoders)

| Subject | Times a channel became bad | Total bad time (s) | Channels |
| --- | --- | --- | --- |
| 01 | 0 | 0.000 |  |
| 02 | 0 | 0.000 |  |
| 03 | 0 | 0.000 |  |
| 04 | 0 | 0.000 |  |
| 05 | 0 | 0.000 |  |
| 06 | 0 | 0.000 |  |
| 07 | 0 | 0.000 |  |
| 08 | 0 | 0.000 |  |
| 09 | 0 | 0.000 |  |
| mean | 0.000 | 0.000 |  |

## Fault test (`1test` copy; bad-channel times are the same for all decoders)

| Subject | Fault | Bad after start (s) | Good after end (s) | Trials overlapping | csp_lda fault | tangent_space fault | eegnet fault | csp_lda clean | tangent_space clean | eegnet clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | FC1 hold 600-900 s | 6.400 | 5.000 | 38 | 0.591 | 0.666 | 0.608 | 0.613 | 0.641 | 0.605 |
| 01 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.607 | 0.646 | 0.624 | 0.617 | 0.648 | 0.627 |
| 02 | FC1 hold 600-900 s | 6.700 | 5.000 | 38 | 0.423 | 0.314 | 0.253 | 0.441 | 0.377 | 0.245 |
| 02 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.371 | 0.414 | 0.394 | 0.366 | 0.447 | 0.411 |
| 03 | FC1 hold 600-900 s | 6.300 | 5.000 | 38 | 0.534 | 0.605 | 0.613 | 0.554 | 0.603 | 0.616 |
| 03 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.554 | 0.577 | 0.616 | 0.566 | 0.619 | 0.621 |
| 04 | FC1 hold 600-900 s | 6.600 | 5.000 | 38 | 0.473 | 0.434 | 0.468 | 0.452 | 0.449 | 0.461 |
| 04 | CP2 noise 1200-1500 s | 5.500 | 5.300 | 37 | 0.350 | 0.441 | 0.339 | 0.390 | 0.462 | 0.351 |
| 05 | FC1 hold 600-900 s | 6.000 | 5.000 | 38 | 0.330 | 0.280 | 0.387 | 0.289 | 0.348 | 0.367 |
| 05 | CP2 noise 1200-1500 s | 9.200 | 5.300 | 37 | 0.326 | 0.399 | 0.418 | 0.309 | 0.414 | 0.411 |
| 06 | FC1 hold 600-900 s | 6.600 | 5.000 | 38 | 0.470 | 0.370 | 0.409 | 0.468 | 0.407 | 0.405 |
| 06 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.392 | 0.328 | 0.402 | 0.404 | 0.335 | 0.405 |
| 07 | FC1 hold 600-900 s | 6.600 | 5.000 | 38 | 0.411 | 0.509 | 0.573 | 0.403 | 0.550 | 0.581 |
| 07 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.466 | 0.596 | 0.561 | 0.474 | 0.610 | 0.572 |
| 08 | FC1 hold 600-900 s | 6.600 | 5.000 | 38 | 0.541 | 0.478 | 0.480 | 0.540 | 0.505 | 0.480 |
| 08 | CP2 noise 1200-1500 s | 5.600 | 5.300 | 37 | 0.447 | 0.422 | 0.571 | 0.515 | 0.517 | 0.578 |
| 09 | FC1 hold 600-900 s | 6.300 | 5.000 | 38 | 0.576 | 0.534 | 0.518 | 0.586 | 0.592 | 0.524 |
| 09 | CP2 noise 1200-1500 s | 5.700 | 5.300 | 37 | 0.523 | 0.494 | 0.497 | 0.563 | 0.521 | 0.500 |
| mean | FC1 hold 600-900 s | 6.456 | 5.000 | 38.0 | 0.483 | 0.466 | 0.479 | 0.483 | 0.497 | 0.476 |
| mean | CP2 noise 1200-1500 s | 6.000 | 5.300 | 37.0 | 0.448 | 0.480 | 0.491 | 0.467 | 0.508 | 0.497 |

Fault accuracy: imagery-period accuracy (smoothing + skipping) of the trials whose imagery overlaps the fault, on the fault copy and on the clean recording.
