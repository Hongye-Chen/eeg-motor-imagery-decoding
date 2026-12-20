# BNCI2014_001 - Real-Time Window-Length Sweep

- Subjects: 1, 2, 3, 4, 5, 6, 7, 8, 9 | Models: csp_lda, tangent_space, eegnet | Window lengths: 0.5 s, 1 s, 1.5 s, 2 s, 3 s, 4 s
- Decision times: 0.1-4 s after the cue (40 values) | Training crops: tau = W to 4 s every 0.5 s
- Validation: `0train` run 5 (trained on runs 0-4) | Test: `1test` (CSP + LDA and tangent space retrained on all `0train` runs; EEGNet uses its val model)
- Filter: Butterworth band-pass 8-32 Hz, order 4, causal; mean group delay 8-32 Hz = 42.027 ms
- Standardizer: factor_new = 0.001, init_block = 1000, eps = 0.0001
- EEGNet seeds: 42, 43, 44 | early stopping on run 5 crops
- EEGNet training: max_epochs = 500, min_epochs = 100, select_after = 20, patience = 75, batch_size = 64, lr = 0.001, weight_decay = 0.0001, monitor = val_acc, bn_recalibrate = False
- Windows start at sample >= 0 and end at sample >= 1000; others are skipped
- Imagery-period accuracy: mean over the decision times

## Test (`1test`)

| Subject | Model | Offline | Causal 4 s | 0.5 s | 1 s | 1.5 s | 2 s | 3 s | 4 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | csp_lda | 0.740 | 0.733 | 0.561 | 0.585 | 0.588 | 0.584 | 0.549 | 0.478 |
| 01 | tangent_space | 0.816 | 0.806 | 0.567 | 0.603 | 0.609 | 0.601 | 0.559 | 0.498 |
| 01 | eegnet seed 42 | - | 0.615 | 0.563 | 0.621 | 0.589 | 0.573 | 0.493 | 0.405 |
| 01 | eegnet seed 43 | - | 0.681 | 0.530 | 0.610 | 0.577 | 0.580 | 0.501 | 0.425 |
| 01 | eegnet seed 44 | - | 0.694 | 0.550 | 0.615 | 0.565 | 0.592 | 0.489 | 0.423 |
| 01 | eegnet mean over seeds | 0.661 | 0.663 | 0.548 | 0.616 | 0.577 | 0.582 | 0.494 | 0.417 |
| 02 | csp_lda | 0.528 | 0.535 | 0.364 | 0.381 | 0.373 | 0.377 | 0.367 | 0.368 |
| 02 | tangent_space | 0.562 | 0.517 | 0.367 | 0.382 | 0.404 | 0.403 | 0.396 | 0.389 |
| 02 | eegnet seed 42 | - | 0.316 | 0.307 | 0.330 | 0.338 | 0.345 | 0.329 | 0.253 |
| 02 | eegnet seed 43 | - | 0.438 | 0.323 | 0.333 | 0.333 | 0.332 | 0.266 | 0.280 |
| 02 | eegnet seed 44 | - | 0.396 | 0.317 | 0.330 | 0.348 | 0.339 | 0.351 | 0.297 |
| 02 | eegnet mean over seeds | 0.292 | 0.383 | 0.316 | 0.331 | 0.339 | 0.338 | 0.316 | 0.277 |
| 03 | csp_lda | 0.715 | 0.698 | 0.574 | 0.589 | 0.577 | 0.552 | 0.491 | 0.430 |
| 03 | tangent_space | 0.823 | 0.819 | 0.587 | 0.617 | 0.618 | 0.617 | 0.572 | 0.501 |
| 03 | eegnet seed 42 | - | 0.774 | 0.570 | 0.627 | 0.631 | 0.609 | 0.561 | 0.427 |
| 03 | eegnet seed 43 | - | 0.830 | 0.553 | 0.637 | 0.616 | 0.596 | 0.551 | 0.467 |
| 03 | eegnet seed 44 | - | 0.861 | 0.571 | 0.614 | 0.612 | 0.599 | 0.536 | 0.471 |
| 03 | eegnet mean over seeds | 0.831 | 0.822 | 0.565 | 0.626 | 0.620 | 0.601 | 0.549 | 0.455 |
| 04 | csp_lda | 0.639 | 0.642 | 0.403 | 0.437 | 0.418 | 0.449 | 0.393 | 0.470 |
| 04 | tangent_space | 0.642 | 0.632 | 0.404 | 0.430 | 0.462 | 0.463 | 0.463 | 0.456 |
| 04 | eegnet seed 42 | - | 0.448 | 0.313 | 0.394 | 0.417 | 0.359 | 0.354 | 0.287 |
| 04 | eegnet seed 43 | - | 0.472 | 0.297 | 0.361 | 0.343 | 0.357 | 0.346 | 0.275 |
| 04 | eegnet seed 44 | - | 0.486 | 0.312 | 0.347 | 0.348 | 0.384 | 0.385 | 0.295 |
| 04 | eegnet mean over seeds | 0.435 | 0.469 | 0.307 | 0.368 | 0.369 | 0.367 | 0.361 | 0.286 |
| 05 | csp_lda | 0.323 | 0.295 | 0.296 | 0.328 | 0.337 | 0.276 | 0.317 | 0.260 |
| 05 | tangent_space | 0.490 | 0.469 | 0.334 | 0.357 | 0.372 | 0.397 | 0.398 | 0.351 |
| 05 | eegnet seed 42 | - | 0.309 | 0.337 | 0.407 | 0.418 | 0.414 | 0.360 | 0.263 |
| 05 | eegnet seed 43 | - | 0.302 | 0.342 | 0.351 | 0.411 | 0.414 | 0.389 | 0.251 |
| 05 | eegnet seed 44 | - | 0.420 | 0.340 | 0.349 | 0.378 | 0.384 | 0.360 | 0.316 |
| 05 | eegnet mean over seeds | 0.323 | 0.344 | 0.340 | 0.369 | 0.402 | 0.404 | 0.370 | 0.277 |
| 06 | csp_lda | 0.486 | 0.438 | 0.366 | 0.399 | 0.412 | 0.404 | 0.379 | 0.351 |
| 06 | tangent_space | 0.559 | 0.552 | 0.366 | 0.386 | 0.390 | 0.402 | 0.408 | 0.405 |
| 06 | eegnet seed 42 | - | 0.351 | 0.308 | 0.357 | 0.362 | 0.340 | 0.351 | 0.257 |
| 06 | eegnet seed 43 | - | 0.372 | 0.318 | 0.365 | 0.368 | 0.352 | 0.359 | 0.291 |
| 06 | eegnet seed 44 | - | 0.361 | 0.316 | 0.357 | 0.361 | 0.346 | 0.328 | 0.271 |
| 06 | eegnet mean over seeds | 0.392 | 0.361 | 0.314 | 0.360 | 0.364 | 0.346 | 0.346 | 0.273 |
| 07 | csp_lda | 0.545 | 0.552 | 0.495 | 0.496 | 0.491 | 0.469 | 0.412 | 0.338 |
| 07 | tangent_space | 0.684 | 0.681 | 0.544 | 0.575 | 0.581 | 0.560 | 0.488 | 0.390 |
| 07 | eegnet seed 42 | - | 0.583 | 0.509 | 0.576 | 0.567 | 0.561 | 0.496 | 0.375 |
| 07 | eegnet seed 43 | - | 0.615 | 0.398 | 0.554 | 0.559 | 0.559 | 0.495 | 0.389 |
| 07 | eegnet seed 44 | - | 0.601 | 0.507 | 0.570 | 0.520 | 0.549 | 0.448 | 0.380 |
| 07 | eegnet mean over seeds | 0.534 | 0.600 | 0.471 | 0.566 | 0.549 | 0.556 | 0.480 | 0.382 |
| 08 | csp_lda | 0.705 | 0.743 | 0.497 | 0.554 | 0.552 | 0.544 | 0.511 | 0.448 |
| 08 | tangent_space | 0.688 | 0.705 | 0.508 | 0.554 | 0.568 | 0.573 | 0.532 | 0.445 |
| 08 | eegnet seed 42 | - | 0.660 | 0.471 | 0.540 | 0.548 | 0.526 | 0.485 | 0.407 |
| 08 | eegnet seed 43 | - | 0.694 | 0.483 | 0.545 | 0.558 | 0.533 | 0.491 | 0.425 |
| 08 | eegnet seed 44 | - | 0.753 | 0.503 | 0.538 | 0.554 | 0.545 | 0.483 | 0.423 |
| 08 | eegnet mean over seeds | 0.707 | 0.703 | 0.486 | 0.541 | 0.553 | 0.535 | 0.486 | 0.418 |
| 09 | csp_lda | 0.771 | 0.764 | 0.561 | 0.594 | 0.596 | 0.587 | 0.551 | 0.505 |
| 09 | tangent_space | 0.764 | 0.767 | 0.507 | 0.507 | 0.524 | 0.540 | 0.522 | 0.515 |
| 09 | eegnet seed 42 | - | 0.688 | 0.492 | 0.502 | 0.525 | 0.528 | 0.455 | 0.341 |
| 09 | eegnet seed 43 | - | 0.653 | 0.448 | 0.526 | 0.536 | 0.523 | 0.452 | 0.320 |
| 09 | eegnet seed 44 | - | 0.757 | 0.497 | 0.517 | 0.500 | 0.508 | 0.455 | 0.365 |
| 09 | eegnet mean over seeds | 0.738 | 0.699 | 0.479 | 0.515 | 0.521 | 0.520 | 0.454 | 0.342 |
| mean | csp_lda | 0.606 | 0.600 | 0.458 | 0.485 | 0.483 | 0.471 | 0.441 | 0.405 |
| mean | tangent_space | 0.670 | 0.661 | 0.465 | 0.490 | 0.503 | 0.506 | 0.482 | 0.439 |
| mean | eegnet seed 42 | - | 0.527 | 0.430 | 0.484 | 0.488 | 0.473 | 0.432 | 0.335 |
| mean | eegnet seed 43 | - | 0.562 | 0.410 | 0.476 | 0.478 | 0.472 | 0.428 | 0.347 |
| mean | eegnet seed 44 | - | 0.592 | 0.435 | 0.471 | 0.465 | 0.472 | 0.426 | 0.360 |
| mean | eegnet mean over seeds | 0.546 | 0.560 | 0.425 | 0.477 | 0.477 | 0.472 | 0.429 | 0.347 |

## Validation (`0train` run 5)

| Subject | Model | 0.5 s | 1 s | 1.5 s | 2 s | 3 s | 4 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | csp_lda | 0.520 | 0.560 | 0.594 | 0.583 | 0.528 | 0.499 |
| 01 | tangent_space | 0.532 | 0.575 | 0.582 | 0.603 | 0.570 | 0.526 |
| 01 | eegnet seed 42 | 0.556 | 0.615 | 0.614 | 0.646 | 0.526 | 0.416 |
| 01 | eegnet seed 43 | 0.532 | 0.627 | 0.615 | 0.624 | 0.557 | 0.414 |
| 01 | eegnet seed 44 | 0.541 | 0.623 | 0.605 | 0.637 | 0.461 | 0.427 |
| 01 | eegnet mean over seeds | 0.543 | 0.622 | 0.611 | 0.636 | 0.515 | 0.419 |
| 02 | csp_lda | 0.379 | 0.370 | 0.384 | 0.372 | 0.343 | 0.341 |
| 02 | tangent_space | 0.352 | 0.376 | 0.384 | 0.401 | 0.409 | 0.312 |
| 02 | eegnet seed 42 | 0.320 | 0.354 | 0.446 | 0.427 | 0.351 | 0.271 |
| 02 | eegnet seed 43 | 0.344 | 0.405 | 0.363 | 0.377 | 0.291 | 0.291 |
| 02 | eegnet seed 44 | 0.343 | 0.381 | 0.406 | 0.434 | 0.379 | 0.286 |
| 02 | eegnet mean over seeds | 0.336 | 0.380 | 0.405 | 0.412 | 0.340 | 0.283 |
| 03 | csp_lda | 0.539 | 0.542 | 0.563 | 0.540 | 0.509 | 0.454 |
| 03 | tangent_space | 0.505 | 0.550 | 0.571 | 0.546 | 0.517 | 0.432 |
| 03 | eegnet seed 42 | 0.525 | 0.573 | 0.586 | 0.542 | 0.507 | 0.382 |
| 03 | eegnet seed 43 | 0.536 | 0.564 | 0.588 | 0.548 | 0.504 | 0.406 |
| 03 | eegnet seed 44 | 0.504 | 0.570 | 0.592 | 0.559 | 0.477 | 0.437 |
| 03 | eegnet mean over seeds | 0.522 | 0.569 | 0.589 | 0.550 | 0.496 | 0.409 |
| 04 | csp_lda | 0.348 | 0.408 | 0.418 | 0.422 | 0.424 | 0.373 |
| 04 | tangent_space | 0.352 | 0.410 | 0.429 | 0.429 | 0.424 | 0.422 |
| 04 | eegnet seed 42 | 0.309 | 0.394 | 0.459 | 0.393 | 0.369 | 0.280 |
| 04 | eegnet seed 43 | 0.320 | 0.364 | 0.354 | 0.367 | 0.352 | 0.260 |
| 04 | eegnet seed 44 | 0.321 | 0.349 | 0.408 | 0.390 | 0.379 | 0.278 |
| 04 | eegnet mean over seeds | 0.317 | 0.369 | 0.407 | 0.384 | 0.366 | 0.273 |
| 05 | csp_lda | 0.330 | 0.322 | 0.324 | 0.359 | 0.333 | 0.284 |
| 05 | tangent_space | 0.295 | 0.284 | 0.281 | 0.279 | 0.289 | 0.303 |
| 05 | eegnet seed 42 | 0.366 | 0.479 | 0.482 | 0.491 | 0.380 | 0.250 |
| 05 | eegnet seed 43 | 0.375 | 0.395 | 0.484 | 0.497 | 0.442 | 0.244 |
| 05 | eegnet seed 44 | 0.348 | 0.416 | 0.412 | 0.431 | 0.386 | 0.320 |
| 05 | eegnet mean over seeds | 0.363 | 0.430 | 0.459 | 0.473 | 0.403 | 0.272 |
| 06 | csp_lda | 0.341 | 0.352 | 0.354 | 0.346 | 0.365 | 0.359 |
| 06 | tangent_space | 0.338 | 0.335 | 0.360 | 0.359 | 0.351 | 0.379 |
| 06 | eegnet seed 42 | 0.303 | 0.361 | 0.318 | 0.338 | 0.357 | 0.258 |
| 06 | eegnet seed 43 | 0.298 | 0.334 | 0.353 | 0.397 | 0.281 | 0.255 |
| 06 | eegnet seed 44 | 0.295 | 0.339 | 0.332 | 0.363 | 0.327 | 0.297 |
| 06 | eegnet mean over seeds | 0.299 | 0.345 | 0.334 | 0.366 | 0.321 | 0.270 |
| 07 | csp_lda | 0.526 | 0.556 | 0.590 | 0.558 | 0.501 | 0.397 |
| 07 | tangent_space | 0.470 | 0.502 | 0.505 | 0.512 | 0.487 | 0.423 |
| 07 | eegnet seed 42 | 0.515 | 0.584 | 0.602 | 0.591 | 0.521 | 0.379 |
| 07 | eegnet seed 43 | 0.437 | 0.570 | 0.574 | 0.577 | 0.600 | 0.401 |
| 07 | eegnet seed 44 | 0.529 | 0.571 | 0.518 | 0.555 | 0.496 | 0.390 |
| 07 | eegnet mean over seeds | 0.493 | 0.575 | 0.565 | 0.574 | 0.539 | 0.390 |
| 08 | csp_lda | 0.484 | 0.538 | 0.556 | 0.544 | 0.526 | 0.436 |
| 08 | tangent_space | 0.494 | 0.523 | 0.541 | 0.548 | 0.542 | 0.495 |
| 08 | eegnet seed 42 | 0.457 | 0.508 | 0.532 | 0.540 | 0.477 | 0.397 |
| 08 | eegnet seed 43 | 0.491 | 0.552 | 0.552 | 0.535 | 0.459 | 0.399 |
| 08 | eegnet seed 44 | 0.511 | 0.538 | 0.545 | 0.488 | 0.488 | 0.399 |
| 08 | eegnet mean over seeds | 0.486 | 0.533 | 0.543 | 0.521 | 0.475 | 0.398 |
| 09 | csp_lda | 0.498 | 0.551 | 0.582 | 0.604 | 0.613 | 0.591 |
| 09 | tangent_space | 0.433 | 0.469 | 0.501 | 0.545 | 0.574 | 0.544 |
| 09 | eegnet seed 42 | 0.419 | 0.453 | 0.491 | 0.516 | 0.454 | 0.386 |
| 09 | eegnet seed 43 | 0.401 | 0.496 | 0.500 | 0.515 | 0.461 | 0.368 |
| 09 | eegnet seed 44 | 0.413 | 0.455 | 0.477 | 0.520 | 0.443 | 0.393 |
| 09 | eegnet mean over seeds | 0.411 | 0.468 | 0.489 | 0.517 | 0.453 | 0.382 |
| mean | csp_lda | 0.440 | 0.467 | 0.485 | 0.481 | 0.460 | 0.415 |
| mean | tangent_space | 0.419 | 0.447 | 0.462 | 0.469 | 0.463 | 0.426 |
| mean | eegnet seed 42 | 0.419 | 0.480 | 0.503 | 0.498 | 0.438 | 0.335 |
| mean | eegnet seed 43 | 0.415 | 0.479 | 0.487 | 0.493 | 0.439 | 0.338 |
| mean | eegnet seed 44 | 0.423 | 0.471 | 0.477 | 0.486 | 0.426 | 0.359 |
| mean | eegnet mean over seeds | 0.419 | 0.477 | 0.489 | 0.492 | 0.434 | 0.344 |

## Skipped windows (sum over the decision times)

| Subject | Model | Split | 0.5 s | 1 s | 1.5 s | 2 s | 3 s | 4 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 01 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 01 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 01 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 01 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 01 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 01 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 02 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 02 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 03 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 03 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 04 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 04 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 05 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 05 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 06 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 06 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 07 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 07 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 08 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | csp_lda | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | tangent_space | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | eegnet seed 42 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | eegnet seed 43 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | eegnet seed 44 | test | 9 | 9 | 9 | 9 | 9 | 9 |
| 09 | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | eegnet mean over seeds | test | 9 | 9 | 9 | 9 | 9 | 9 |
| total | csp_lda | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | csp_lda | test | 81 | 81 | 81 | 81 | 81 | 81 |
| total | tangent_space | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | tangent_space | test | 81 | 81 | 81 | 81 | 81 | 81 |
| total | eegnet seed 42 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | eegnet seed 42 | test | 81 | 81 | 81 | 81 | 81 | 81 |
| total | eegnet seed 43 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | eegnet seed 43 | test | 81 | 81 | 81 | 81 | 81 | 81 |
| total | eegnet seed 44 | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | eegnet seed 44 | test | 81 | 81 | 81 | 81 | 81 | 81 |
| total | eegnet mean over seeds | val | 0 | 0 | 0 | 0 | 0 | 0 |
| total | eegnet mean over seeds | test | 81 | 81 | 81 | 81 | 81 | 81 |

## Chosen window per decoder

- Rule: per decoder: the shortest window whose val imagery-period accuracy, averaged over subjects (EEGNet: mean over seeds), is within 0.01 of that decoder's best
- Values: val imagery-period accuracy, mean over subjects

| Model | 0.5 s | 1 s | 1.5 s | 2 s | 3 s | 4 s | Best | Chosen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| csp_lda | 0.440 | 0.467 | 0.485 | 0.481 | 0.460 | 0.415 | 1.5 s (0.485) | 1.5 s (0.485) |
| tangent_space | 0.419 | 0.447 | 0.462 | 0.469 | 0.463 | 0.426 | 2 s (0.469) | 1.5 s (0.462) |
| eegnet | 0.419 | 0.477 | 0.489 | 0.492 | 0.434 | 0.344 | 2 s (0.492) | 1.5 s (0.489) |
