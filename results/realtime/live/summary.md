# BNCI2014_001 - live runs

- Live runs: `results/realtime/live` | sweep: `results/realtime/window_sweep`
- Runs: 27 | subjects [1, 2, 3, 4, 5, 6, 7, 8, 9] | 250 Hz | one decision every 100 ms
- Imagery decisions: 0 < tau <= 4 s, tau = (counter + 1 - cue_sample) / 250; decision k of a trial: k = ceil(tau / 0.1 s), 1 to 40
- eegnet: offline and causal 4 s accuracies are the mean over seeds 42, 43, 44; everything else is seed 42
- Statistics: percentiles from numpy (linear interpolation); SD with ddof = 1

## Runs

| Subject | Model | Samples received | Samples expected | Dropped samples | Decisions | Match | Max prob diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 1 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 1 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 2 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 2 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 2 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 3 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 3 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 3 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 4 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 4 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 4 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 5 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 5 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 5 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 6 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 6 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 6 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 7 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 7 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 7 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 8 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 8 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 8 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |
| 9 | csp_lda | 580410 | 580410 | 0 | 23177 | true | 0 |
| 9 | tangent_space | 580410 | 580410 | 0 | 23177 | true | 0 |
| 9 | eegnet | 580410 | 580410 | 0 | 23177 | true | 0 |

| Model | Runs | Matched | Decisions | Dropped samples |
| --- | --- | --- | --- | --- |
| csp_lda | 9 | 9 | 208593 | 0 |
| tangent_space | 9 | 9 | 208593 | 0 |
| eegnet | 9 | 9 | 208593 | 0 |

## Timing per decision (ms, pooled over subjects)

| Model | Measure | Median | P95 | P99 | Max |
| --- | --- | --- | --- | --- | --- |
| csp_lda | end-to-end latency | 0.865 | 1.159 | 1.299 | 43.348 |
| csp_lda | delivery delay | 0.145 | 0.314 | 0.335 | 0.487 |
| csp_lda | processing | 0.786 | 1.064 | 1.202 | 43.297 |
| csp_lda | filter step | 0.198 | 0.311 | 0.335 | 0.809 |
| csp_lda | quality step | 0.107 | 0.276 | 0.365 | 0.612 |
| csp_lda | decode step | 0.449 | 0.633 | 0.740 | 43.097 |
| csp_lda | smooth step | 0.011 | 0.015 | 0.019 | 0.305 |
| tangent_space | end-to-end latency | 1.370 | 1.726 | 1.857 | 57.672 |
| tangent_space | delivery delay | 0.148 | 0.317 | 0.336 | 0.472 |
| tangent_space | processing | 1.297 | 1.637 | 1.767 | 57.578 |
| tangent_space | filter step | 0.197 | 0.313 | 0.339 | 0.837 |
| tangent_space | quality step | 0.107 | 0.269 | 0.365 | 0.607 |
| tangent_space | decode step | 0.953 | 1.200 | 1.328 | 57.254 |
| tangent_space | smooth step | 0.009 | 0.012 | 0.014 | 0.161 |
| eegnet | end-to-end latency | 1.938 | 2.271 | 2.442 | 95.775 |
| eegnet | delivery delay | 0.148 | 0.320 | 0.336 | 0.487 |
| eegnet | processing | 1.860 | 2.187 | 2.353 | 95.679 |
| eegnet | filter step | 0.193 | 0.310 | 0.394 | 0.931 |
| eegnet | quality step | 0.106 | 0.257 | 0.354 | 0.548 |
| eegnet | decode step | 1.515 | 1.787 | 1.957 | 95.317 |
| eegnet | smooth step | 0.013 | 0.017 | 0.023 | 0.166 |

## Timing per decision and subject (ms)

| Model | Measure | Subject | Median | P95 | P99 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| csp_lda | end-to-end latency | 1 | 0.868 | 1.171 | 1.291 | 40.268 |
| csp_lda | end-to-end latency | 2 | 0.866 | 1.156 | 1.303 | 41.387 |
| csp_lda | end-to-end latency | 3 | 0.874 | 1.165 | 1.314 | 1.886 |
| csp_lda | end-to-end latency | 4 | 0.846 | 1.139 | 1.263 | 34.560 |
| csp_lda | end-to-end latency | 5 | 0.872 | 1.169 | 1.312 | 43.348 |
| csp_lda | end-to-end latency | 6 | 0.880 | 1.183 | 1.327 | 1.951 |
| csp_lda | end-to-end latency | 7 | 0.857 | 1.144 | 1.283 | 42.847 |
| csp_lda | end-to-end latency | 8 | 0.843 | 1.140 | 1.271 | 1.508 |
| csp_lda | end-to-end latency | 9 | 0.872 | 1.162 | 1.322 | 40.889 |
| csp_lda | delivery delay | 1 | 0.142 | 0.335 | 0.346 | 0.430 |
| csp_lda | delivery delay | 2 | 0.144 | 0.316 | 0.326 | 0.487 |
| csp_lda | delivery delay | 3 | 0.159 | 0.311 | 0.327 | 0.407 |
| csp_lda | delivery delay | 4 | 0.138 | 0.279 | 0.314 | 0.405 |
| csp_lda | delivery delay | 5 | 0.154 | 0.312 | 0.327 | 0.451 |
| csp_lda | delivery delay | 6 | 0.205 | 0.313 | 0.330 | 0.435 |
| csp_lda | delivery delay | 7 | 0.145 | 0.283 | 0.320 | 0.411 |
| csp_lda | delivery delay | 8 | 0.131 | 0.301 | 0.316 | 0.429 |
| csp_lda | delivery delay | 9 | 0.168 | 0.320 | 0.333 | 0.475 |
| csp_lda | processing | 1 | 0.789 | 1.076 | 1.195 | 40.201 |
| csp_lda | processing | 2 | 0.788 | 1.065 | 1.208 | 41.299 |
| csp_lda | processing | 3 | 0.792 | 1.068 | 1.216 | 1.759 |
| csp_lda | processing | 4 | 0.774 | 1.046 | 1.166 | 34.492 |
| csp_lda | processing | 5 | 0.790 | 1.070 | 1.210 | 43.297 |
| csp_lda | processing | 6 | 0.798 | 1.082 | 1.227 | 1.807 |
| csp_lda | processing | 7 | 0.781 | 1.051 | 1.188 | 42.782 |
| csp_lda | processing | 8 | 0.773 | 1.048 | 1.180 | 1.411 |
| csp_lda | processing | 9 | 0.792 | 1.065 | 1.221 | 40.816 |
| csp_lda | filter step | 1 | 0.200 | 0.299 | 0.395 | 0.681 |
| csp_lda | filter step | 2 | 0.193 | 0.309 | 0.330 | 0.793 |
| csp_lda | filter step | 3 | 0.218 | 0.318 | 0.409 | 0.724 |
| csp_lda | filter step | 4 | 0.192 | 0.307 | 0.325 | 0.807 |
| csp_lda | filter step | 5 | 0.218 | 0.319 | 0.406 | 0.804 |
| csp_lda | filter step | 6 | 0.227 | 0.319 | 0.409 | 0.796 |
| csp_lda | filter step | 7 | 0.194 | 0.309 | 0.327 | 0.669 |
| csp_lda | filter step | 8 | 0.191 | 0.307 | 0.327 | 0.700 |
| csp_lda | filter step | 9 | 0.205 | 0.320 | 0.382 | 0.809 |
| csp_lda | quality step | 1 | 0.107 | 0.299 | 0.382 | 0.611 |
| csp_lda | quality step | 2 | 0.108 | 0.262 | 0.368 | 0.541 |
| csp_lda | quality step | 3 | 0.106 | 0.284 | 0.363 | 0.553 |
| csp_lda | quality step | 4 | 0.106 | 0.242 | 0.346 | 0.530 |
| csp_lda | quality step | 5 | 0.107 | 0.291 | 0.366 | 0.512 |
| csp_lda | quality step | 6 | 0.108 | 0.302 | 0.366 | 0.543 |
| csp_lda | quality step | 7 | 0.106 | 0.254 | 0.357 | 0.612 |
| csp_lda | quality step | 8 | 0.107 | 0.179 | 0.356 | 0.519 |
| csp_lda | quality step | 9 | 0.110 | 0.272 | 0.368 | 0.532 |
| csp_lda | decode step | 1 | 0.445 | 0.644 | 0.740 | 39.895 |
| csp_lda | decode step | 2 | 0.452 | 0.646 | 0.753 | 40.928 |
| csp_lda | decode step | 3 | 0.451 | 0.628 | 0.735 | 0.997 |
| csp_lda | decode step | 4 | 0.448 | 0.624 | 0.722 | 34.188 |
| csp_lda | decode step | 5 | 0.448 | 0.624 | 0.736 | 43.097 |
| csp_lda | decode step | 6 | 0.450 | 0.628 | 0.746 | 1.008 |
| csp_lda | decode step | 7 | 0.449 | 0.636 | 0.747 | 42.479 |
| csp_lda | decode step | 8 | 0.447 | 0.626 | 0.729 | 0.966 |
| csp_lda | decode step | 9 | 0.450 | 0.637 | 0.745 | 40.506 |
| csp_lda | smooth step | 1 | 0.011 | 0.015 | 0.019 | 0.250 |
| csp_lda | smooth step | 2 | 0.011 | 0.015 | 0.019 | 0.255 |
| csp_lda | smooth step | 3 | 0.012 | 0.015 | 0.019 | 0.305 |
| csp_lda | smooth step | 4 | 0.011 | 0.015 | 0.018 | 0.200 |
| csp_lda | smooth step | 5 | 0.012 | 0.015 | 0.019 | 0.174 |
| csp_lda | smooth step | 6 | 0.012 | 0.015 | 0.019 | 0.303 |
| csp_lda | smooth step | 7 | 0.011 | 0.015 | 0.018 | 0.274 |
| csp_lda | smooth step | 8 | 0.011 | 0.015 | 0.018 | 0.177 |
| csp_lda | smooth step | 9 | 0.010 | 0.014 | 0.018 | 0.162 |
| tangent_space | end-to-end latency | 1 | 1.387 | 1.770 | 1.902 | 43.532 |
| tangent_space | end-to-end latency | 2 | 1.368 | 1.727 | 1.852 | 43.840 |
| tangent_space | end-to-end latency | 3 | 1.373 | 1.728 | 1.865 | 2.980 |
| tangent_space | end-to-end latency | 4 | 1.358 | 1.702 | 1.815 | 57.672 |
| tangent_space | end-to-end latency | 5 | 1.373 | 1.724 | 1.875 | 3.235 |
| tangent_space | end-to-end latency | 6 | 1.374 | 1.740 | 1.929 | 38.445 |
| tangent_space | end-to-end latency | 7 | 1.365 | 1.708 | 1.827 | 2.638 |
| tangent_space | end-to-end latency | 8 | 1.357 | 1.693 | 1.816 | 35.358 |
| tangent_space | end-to-end latency | 9 | 1.372 | 1.717 | 1.863 | 41.413 |
| tangent_space | delivery delay | 1 | 0.141 | 0.336 | 0.347 | 0.441 |
| tangent_space | delivery delay | 2 | 0.134 | 0.310 | 0.322 | 0.471 |
| tangent_space | delivery delay | 3 | 0.165 | 0.320 | 0.332 | 0.420 |
| tangent_space | delivery delay | 4 | 0.145 | 0.286 | 0.320 | 0.404 |
| tangent_space | delivery delay | 5 | 0.164 | 0.320 | 0.332 | 0.455 |
| tangent_space | delivery delay | 6 | 0.211 | 0.320 | 0.335 | 0.455 |
| tangent_space | delivery delay | 7 | 0.147 | 0.281 | 0.318 | 0.398 |
| tangent_space | delivery delay | 8 | 0.141 | 0.310 | 0.325 | 0.472 |
| tangent_space | delivery delay | 9 | 0.165 | 0.312 | 0.325 | 0.455 |
| tangent_space | processing | 1 | 1.313 | 1.687 | 1.814 | 43.457 |
| tangent_space | processing | 2 | 1.296 | 1.639 | 1.761 | 43.746 |
| tangent_space | processing | 3 | 1.299 | 1.639 | 1.771 | 2.843 |
| tangent_space | processing | 4 | 1.286 | 1.616 | 1.727 | 57.578 |
| tangent_space | processing | 5 | 1.301 | 1.636 | 1.783 | 3.102 |
| tangent_space | processing | 6 | 1.301 | 1.652 | 1.836 | 38.349 |
| tangent_space | processing | 7 | 1.291 | 1.622 | 1.737 | 2.498 |
| tangent_space | processing | 8 | 1.287 | 1.609 | 1.727 | 35.302 |
| tangent_space | processing | 9 | 1.296 | 1.627 | 1.770 | 41.343 |
| tangent_space | filter step | 1 | 0.201 | 0.304 | 0.337 | 0.768 |
| tangent_space | filter step | 2 | 0.194 | 0.312 | 0.398 | 0.802 |
| tangent_space | filter step | 3 | 0.205 | 0.321 | 0.398 | 0.702 |
| tangent_space | filter step | 4 | 0.193 | 0.309 | 0.325 | 0.648 |
| tangent_space | filter step | 5 | 0.208 | 0.321 | 0.403 | 0.817 |
| tangent_space | filter step | 6 | 0.223 | 0.321 | 0.418 | 0.837 |
| tangent_space | filter step | 7 | 0.194 | 0.309 | 0.327 | 0.660 |
| tangent_space | filter step | 8 | 0.191 | 0.309 | 0.328 | 0.674 |
| tangent_space | filter step | 9 | 0.218 | 0.316 | 0.437 | 0.726 |
| tangent_space | quality step | 1 | 0.106 | 0.291 | 0.373 | 0.534 |
| tangent_space | quality step | 2 | 0.109 | 0.241 | 0.368 | 0.607 |
| tangent_space | quality step | 3 | 0.107 | 0.266 | 0.373 | 0.540 |
| tangent_space | quality step | 4 | 0.105 | 0.169 | 0.350 | 0.527 |
| tangent_space | quality step | 5 | 0.105 | 0.259 | 0.361 | 0.508 |
| tangent_space | quality step | 6 | 0.107 | 0.283 | 0.368 | 0.534 |
| tangent_space | quality step | 7 | 0.106 | 0.267 | 0.358 | 0.523 |
| tangent_space | quality step | 8 | 0.106 | 0.165 | 0.357 | 0.517 |
| tangent_space | quality step | 9 | 0.110 | 0.302 | 0.367 | 0.528 |
| tangent_space | decode step | 1 | 0.969 | 1.257 | 1.390 | 43.029 |
| tangent_space | decode step | 2 | 0.954 | 1.192 | 1.320 | 43.467 |
| tangent_space | decode step | 3 | 0.952 | 1.189 | 1.323 | 2.218 |
| tangent_space | decode step | 4 | 0.952 | 1.193 | 1.300 | 57.254 |
| tangent_space | decode step | 5 | 0.954 | 1.196 | 1.332 | 2.130 |
| tangent_space | decode step | 6 | 0.951 | 1.200 | 1.392 | 37.969 |
| tangent_space | decode step | 7 | 0.952 | 1.191 | 1.297 | 2.100 |
| tangent_space | decode step | 8 | 0.954 | 1.190 | 1.293 | 35.108 |
| tangent_space | decode step | 9 | 0.946 | 1.185 | 1.323 | 41.029 |
| tangent_space | smooth step | 1 | 0.009 | 0.012 | 0.015 | 0.043 |
| tangent_space | smooth step | 2 | 0.009 | 0.012 | 0.014 | 0.155 |
| tangent_space | smooth step | 3 | 0.009 | 0.011 | 0.015 | 0.059 |
| tangent_space | smooth step | 4 | 0.008 | 0.011 | 0.013 | 0.134 |
| tangent_space | smooth step | 5 | 0.009 | 0.011 | 0.015 | 0.161 |
| tangent_space | smooth step | 6 | 0.009 | 0.011 | 0.015 | 0.129 |
| tangent_space | smooth step | 7 | 0.009 | 0.011 | 0.013 | 0.151 |
| tangent_space | smooth step | 8 | 0.009 | 0.011 | 0.013 | 0.117 |
| tangent_space | smooth step | 9 | 0.009 | 0.011 | 0.013 | 0.146 |
| eegnet | end-to-end latency | 1 | 2.015 | 2.374 | 2.578 | 4.074 |
| eegnet | end-to-end latency | 2 | 1.928 | 2.258 | 2.419 | 4.010 |
| eegnet | end-to-end latency | 3 | 1.934 | 2.253 | 2.406 | 3.892 |
| eegnet | end-to-end latency | 4 | 1.926 | 2.246 | 2.384 | 94.962 |
| eegnet | end-to-end latency | 5 | 1.930 | 2.251 | 2.424 | 3.896 |
| eegnet | end-to-end latency | 6 | 1.919 | 2.252 | 2.479 | 3.946 |
| eegnet | end-to-end latency | 7 | 1.926 | 2.259 | 2.383 | 95.775 |
| eegnet | end-to-end latency | 8 | 1.934 | 2.250 | 2.389 | 3.023 |
| eegnet | end-to-end latency | 9 | 1.936 | 2.255 | 2.435 | 3.847 |
| eegnet | delivery delay | 1 | 0.138 | 0.336 | 0.347 | 0.428 |
| eegnet | delivery delay | 2 | 0.144 | 0.316 | 0.327 | 0.487 |
| eegnet | delivery delay | 3 | 0.165 | 0.321 | 0.332 | 0.416 |
| eegnet | delivery delay | 4 | 0.146 | 0.284 | 0.322 | 0.410 |
| eegnet | delivery delay | 5 | 0.162 | 0.321 | 0.332 | 0.461 |
| eegnet | delivery delay | 6 | 0.210 | 0.321 | 0.335 | 0.431 |
| eegnet | delivery delay | 7 | 0.144 | 0.284 | 0.322 | 0.413 |
| eegnet | delivery delay | 8 | 0.142 | 0.312 | 0.327 | 0.423 |
| eegnet | delivery delay | 9 | 0.169 | 0.322 | 0.333 | 0.482 |
| eegnet | processing | 1 | 1.937 | 2.289 | 2.486 | 3.941 |
| eegnet | processing | 2 | 1.853 | 2.176 | 2.335 | 3.878 |
| eegnet | processing | 3 | 1.856 | 2.166 | 2.321 | 3.758 |
| eegnet | processing | 4 | 1.848 | 2.162 | 2.298 | 94.877 |
| eegnet | processing | 5 | 1.851 | 2.167 | 2.341 | 3.765 |
| eegnet | processing | 6 | 1.839 | 2.166 | 2.380 | 3.810 |
| eegnet | processing | 7 | 1.850 | 2.173 | 2.300 | 95.679 |
| eegnet | processing | 8 | 1.858 | 2.169 | 2.310 | 2.901 |
| eegnet | processing | 9 | 1.857 | 2.170 | 2.344 | 3.701 |
| eegnet | filter step | 1 | 0.203 | 0.297 | 0.349 | 0.730 |
| eegnet | filter step | 2 | 0.192 | 0.308 | 0.342 | 0.888 |
| eegnet | filter step | 3 | 0.194 | 0.315 | 0.401 | 0.705 |
| eegnet | filter step | 4 | 0.191 | 0.307 | 0.326 | 0.931 |
| eegnet | filter step | 5 | 0.193 | 0.310 | 0.402 | 0.818 |
| eegnet | filter step | 6 | 0.195 | 0.319 | 0.447 | 0.768 |
| eegnet | filter step | 7 | 0.193 | 0.309 | 0.332 | 0.712 |
| eegnet | filter step | 8 | 0.188 | 0.301 | 0.328 | 0.664 |
| eegnet | filter step | 9 | 0.194 | 0.320 | 0.443 | 0.692 |
| eegnet | quality step | 1 | 0.111 | 0.317 | 0.383 | 0.548 |
| eegnet | quality step | 2 | 0.106 | 0.164 | 0.344 | 0.505 |
| eegnet | quality step | 3 | 0.107 | 0.280 | 0.357 | 0.500 |
| eegnet | quality step | 4 | 0.106 | 0.167 | 0.343 | 0.491 |
| eegnet | quality step | 5 | 0.105 | 0.264 | 0.352 | 0.496 |
| eegnet | quality step | 6 | 0.105 | 0.252 | 0.346 | 0.510 |
| eegnet | quality step | 7 | 0.108 | 0.169 | 0.344 | 0.511 |
| eegnet | quality step | 8 | 0.105 | 0.162 | 0.347 | 0.512 |
| eegnet | quality step | 9 | 0.106 | 0.259 | 0.353 | 0.530 |
| eegnet | decode step | 1 | 1.574 | 1.880 | 2.077 | 3.140 |
| eegnet | decode step | 2 | 1.515 | 1.779 | 1.939 | 3.086 |
| eegnet | decode step | 3 | 1.503 | 1.754 | 1.935 | 3.133 |
| eegnet | decode step | 4 | 1.511 | 1.773 | 1.909 | 94.570 |
| eegnet | decode step | 5 | 1.505 | 1.768 | 1.946 | 3.060 |
| eegnet | decode step | 6 | 1.491 | 1.759 | 1.983 | 3.166 |
| eegnet | decode step | 7 | 1.509 | 1.767 | 1.909 | 95.317 |
| eegnet | decode step | 8 | 1.526 | 1.777 | 1.919 | 2.436 |
| eegnet | decode step | 9 | 1.508 | 1.770 | 1.950 | 3.078 |
| eegnet | smooth step | 1 | 0.014 | 0.019 | 0.022 | 0.166 |
| eegnet | smooth step | 2 | 0.013 | 0.017 | 0.023 | 0.067 |
| eegnet | smooth step | 3 | 0.013 | 0.018 | 0.024 | 0.139 |
| eegnet | smooth step | 4 | 0.013 | 0.016 | 0.021 | 0.165 |
| eegnet | smooth step | 5 | 0.013 | 0.018 | 0.024 | 0.083 |
| eegnet | smooth step | 6 | 0.013 | 0.018 | 0.025 | 0.150 |
| eegnet | smooth step | 7 | 0.014 | 0.016 | 0.021 | 0.077 |
| eegnet | smooth step | 8 | 0.014 | 0.019 | 0.023 | 0.073 |
| eegnet | smooth step | 9 | 0.013 | 0.016 | 0.023 | 0.082 |

## Decision interval (ms, nominal 100)

| Model | Subject | Mean | SD | P1 | P99 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| csp_lda | 1 | 100.000 | 0.559 | 99.012 | 100.986 | 138.377 |
| csp_lda | 2 | 100.000 | 0.579 | 99.008 | 101.024 | 140.437 |
| csp_lda | 3 | 100.000 | 0.465 | 98.970 | 101.059 | 101.791 |
| csp_lda | 4 | 100.000 | 0.488 | 99.128 | 100.884 | 133.366 |
| csp_lda | 5 | 100.000 | 0.611 | 98.976 | 101.061 | 142.834 |
| csp_lda | 6 | 100.000 | 0.467 | 98.972 | 101.061 | 101.851 |
| csp_lda | 7 | 100.000 | 0.538 | 99.130 | 100.866 | 141.546 |
| csp_lda | 8 | 100.000 | 0.420 | 99.042 | 100.988 | 101.534 |
| csp_lda | 9 | 100.000 | 0.586 | 98.984 | 101.039 | 139.584 |
| csp_lda | pooled | 100.000 | 0.527 | 99.015 | 101.009 | 142.834 |
| tangent_space | 1 | 100.000 | 0.597 | 98.945 | 101.060 | 141.603 |
| tangent_space | 2 | 100.000 | 0.621 | 98.908 | 101.109 | 142.347 |
| tangent_space | 3 | 100.000 | 0.481 | 98.900 | 101.121 | 102.296 |
| tangent_space | 4 | 100.000 | 0.659 | 99.063 | 100.906 | 156.684 |
| tangent_space | 5 | 100.000 | 0.483 | 98.909 | 101.123 | 102.526 |
| tangent_space | 6 | 100.000 | 0.601 | 98.859 | 101.147 | 137.137 |
| tangent_space | 7 | 100.000 | 0.398 | 99.071 | 100.931 | 101.613 |
| tangent_space | 8 | 100.000 | 0.530 | 99.011 | 100.994 | 133.904 |
| tangent_space | 9 | 100.000 | 0.613 | 98.903 | 101.126 | 139.620 |
| tangent_space | pooled | 100.000 | 0.559 | 98.942 | 101.071 | 156.684 |
| eegnet | 1 | 100.000 | 0.472 | 98.932 | 101.086 | 102.674 |
| eegnet | 2 | 100.000 | 0.469 | 98.947 | 101.095 | 102.673 |
| eegnet | 3 | 100.000 | 0.480 | 98.924 | 101.113 | 102.765 |
| eegnet | 4 | 100.000 | 0.950 | 99.062 | 100.929 | 192.692 |
| eegnet | 5 | 100.000 | 0.476 | 98.915 | 101.135 | 102.556 |
| eegnet | 6 | 100.000 | 0.494 | 98.840 | 101.179 | 102.740 |
| eegnet | 7 | 100.000 | 0.962 | 99.065 | 100.965 | 194.231 |
| eegnet | 8 | 100.000 | 0.416 | 99.036 | 100.970 | 101.598 |
| eegnet | 9 | 100.000 | 0.481 | 98.920 | 101.129 | 102.573 |
| eegnet | pooled | 100.000 | 0.612 | 98.956 | 101.069 | 194.231 |

## Sender pacing (pushed_s - due_s, ms)

| Subject | Chunks | Median | P99 | Max |
| --- | --- | --- | --- | --- |
| 1 | 116082 | 0.208 | 0.710 | 1.464 |
| 2 | 116082 | 0.187 | 0.734 | 1.555 |
| 3 | 116082 | 0.183 | 0.730 | 1.406 |
| 4 | 116082 | 0.175 | 0.724 | 3.070 |
| 5 | 116082 | 0.183 | 0.718 | 1.559 |
| 6 | 116082 | 0.189 | 0.718 | 1.506 |
| 7 | 116082 | 0.180 | 0.710 | 1.515 |
| 8 | 116082 | 0.236 | 0.738 | 1.819 |
| 9 | 116082 | 0.190 | 0.738 | 1.449 |
| pooled | 1044738 | 0.193 | 0.725 | 3.070 |

## Marker alignment (|t_marker_s - LSL time of the cue sample|, ms)

| Model | Subject | Cues | Median | P95 | Max |
| --- | --- | --- | --- | --- | --- |
| csp_lda | 1 | 288 | 8.028 | 16.074 | 16.084 |
| csp_lda | 2 | 288 | 8.034 | 16.063 | 16.100 |
| csp_lda | 3 | 288 | 8.034 | 16.068 | 16.092 |
| csp_lda | 4 | 288 | 8.033 | 16.068 | 16.087 |
| csp_lda | 5 | 288 | 8.032 | 16.063 | 16.087 |
| csp_lda | 6 | 288 | 8.033 | 16.057 | 16.083 |
| csp_lda | 7 | 288 | 8.033 | 16.057 | 16.083 |
| csp_lda | 8 | 288 | 8.032 | 16.066 | 16.082 |
| csp_lda | 9 | 288 | 8.035 | 16.068 | 16.082 |
| csp_lda | pooled | 2592 | 8.033 | 16.067 | 16.100 |
| tangent_space | 1 | 288 | 8.028 | 16.074 | 16.084 |
| tangent_space | 2 | 288 | 8.034 | 16.063 | 16.100 |
| tangent_space | 3 | 288 | 8.034 | 16.068 | 16.092 |
| tangent_space | 4 | 288 | 8.033 | 16.068 | 16.087 |
| tangent_space | 5 | 288 | 8.032 | 16.063 | 16.087 |
| tangent_space | 6 | 288 | 8.033 | 16.057 | 16.083 |
| tangent_space | 7 | 288 | 8.033 | 16.057 | 16.083 |
| tangent_space | 8 | 288 | 8.032 | 16.066 | 16.082 |
| tangent_space | 9 | 288 | 8.035 | 16.068 | 16.082 |
| tangent_space | pooled | 2592 | 8.033 | 16.067 | 16.100 |
| eegnet | 1 | 288 | 8.028 | 16.074 | 16.084 |
| eegnet | 2 | 288 | 8.034 | 16.063 | 16.100 |
| eegnet | 3 | 288 | 8.034 | 16.068 | 16.092 |
| eegnet | 4 | 288 | 8.033 | 16.068 | 16.087 |
| eegnet | 5 | 288 | 8.032 | 16.063 | 16.087 |
| eegnet | 6 | 288 | 8.033 | 16.057 | 16.083 |
| eegnet | 7 | 288 | 8.033 | 16.057 | 16.083 |
| eegnet | 8 | 288 | 8.032 | 16.066 | 16.082 |
| eegnet | 9 | 288 | 8.035 | 16.068 | 16.082 |
| eegnet | pooled | 2592 | 8.033 | 16.067 | 16.100 |

## Delay (ms)

| Model | Window | Group delay, mean 8-32 Hz | Group delay, 10 Hz | Window + mean group delay | Window + 10 Hz group delay | Latency median | Latency P99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| csp_lda | 1500 | 42.0 | 78.0 | 1542.0 | 1578.0 | 0.865 | 1.299 |
| tangent_space | 1500 | 42.0 | 78.0 | 1542.0 | 1578.0 | 1.370 | 1.857 |
| eegnet | 1500 | 42.0 | 78.0 | 1542.0 | 1578.0 | 1.938 | 2.442 |

## Accuracy (`1test`; live columns over imagery decisions)

| Model | Subject | Offline | Causal 4 s | Live raw | Live output | Skipped (imagery) | Skipped (all) | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| csp_lda | 1 | 0.740 | 0.733 | 0.584 | 0.584 | 0.046 | 0.137 | true |
| csp_lda | 2 | 0.528 | 0.535 | 0.369 | 0.365 | 0.077 | 0.166 | true |
| csp_lda | 3 | 0.715 | 0.698 | 0.573 | 0.549 | 0.004 | 0.006 | true |
| csp_lda | 4 | 0.639 | 0.642 | 0.418 | 0.413 | 0.019 | 0.210 | true |
| csp_lda | 5 | 0.323 | 0.295 | 0.334 | 0.329 | 0.012 | 0.039 | true |
| csp_lda | 6 | 0.486 | 0.438 | 0.410 | 0.407 | 0.002 | 0.023 | true |
| csp_lda | 7 | 0.545 | 0.552 | 0.487 | 0.466 | 0.030 | 0.162 | true |
| csp_lda | 8 | 0.705 | 0.743 | 0.547 | 0.547 | 0.012 | 0.105 | true |
| csp_lda | 9 | 0.771 | 0.764 | 0.592 | 0.588 | 0.062 | 0.303 | true |
| csp_lda | mean | 0.606 | 0.600 | 0.479 | 0.472 | 0.029 | 0.128 | 9/9 |
| csp_lda | sd | 0.147 | 0.159 | 0.099 | 0.098 | 0.027 | 0.097 |  |
| tangent_space | 1 | 0.816 | 0.806 | 0.603 | 0.604 | 0.046 | 0.137 | true |
| tangent_space | 2 | 0.562 | 0.517 | 0.399 | 0.405 | 0.077 | 0.166 | true |
| tangent_space | 3 | 0.823 | 0.819 | 0.615 | 0.601 | 0.004 | 0.006 | true |
| tangent_space | 4 | 0.642 | 0.632 | 0.459 | 0.462 | 0.019 | 0.210 | true |
| tangent_space | 5 | 0.490 | 0.469 | 0.371 | 0.362 | 0.012 | 0.039 | true |
| tangent_space | 6 | 0.559 | 0.552 | 0.387 | 0.387 | 0.002 | 0.023 | true |
| tangent_space | 7 | 0.684 | 0.681 | 0.577 | 0.566 | 0.030 | 0.162 | true |
| tangent_space | 8 | 0.688 | 0.705 | 0.565 | 0.552 | 0.012 | 0.105 | true |
| tangent_space | 9 | 0.764 | 0.767 | 0.521 | 0.526 | 0.062 | 0.303 | true |
| tangent_space | mean | 0.670 | 0.661 | 0.500 | 0.496 | 0.029 | 0.128 | 9/9 |
| tangent_space | sd | 0.118 | 0.127 | 0.097 | 0.094 | 0.027 | 0.097 |  |
| eegnet | 1 | 0.661 | 0.663 | 0.585 | 0.580 | 0.046 | 0.137 | true |
| eegnet | 2 | 0.292 | 0.383 | 0.336 | 0.333 | 0.077 | 0.166 | true |
| eegnet | 3 | 0.831 | 0.822 | 0.626 | 0.615 | 0.004 | 0.006 | true |
| eegnet | 4 | 0.435 | 0.469 | 0.411 | 0.427 | 0.019 | 0.210 | true |
| eegnet | 5 | 0.323 | 0.344 | 0.415 | 0.408 | 0.012 | 0.039 | true |
| eegnet | 6 | 0.392 | 0.361 | 0.362 | 0.377 | 0.002 | 0.023 | true |
| eegnet | 7 | 0.534 | 0.600 | 0.565 | 0.565 | 0.030 | 0.162 | true |
| eegnet | 8 | 0.707 | 0.703 | 0.550 | 0.547 | 0.012 | 0.105 | true |
| eegnet | 9 | 0.738 | 0.699 | 0.515 | 0.518 | 0.062 | 0.303 | true |
| eegnet | mean | 0.546 | 0.560 | 0.485 | 0.485 | 0.029 | 0.128 | 9/9 |
| eegnet | sd | 0.196 | 0.175 | 0.106 | 0.101 | 0.027 | 0.097 |  |

## Kappa (maximum over decision k)

| Model | Subject | Raw kappa | Raw tau (s) | Smoothed kappa | Smoothed tau (s) |
| --- | --- | --- | --- | --- | --- |
| csp_lda | 1 | 0.722 | 2.35 | 0.741 | 2.85 |
| csp_lda | 2 | 0.375 | 3.85 | 0.343 | 3.75 |
| csp_lda | 3 | 0.667 | 2.05 | 0.653 | 2.85 |
| csp_lda | 4 | 0.417 | 2.45 | 0.394 | 2.65 |
| csp_lda | 5 | 0.176 | 2.55 | 0.213 | 2.55 |
| csp_lda | 6 | 0.319 | 2.65 | 0.329 | 2.85 |
| csp_lda | 7 | 0.560 | 1.95 | 0.495 | 2.15 |
| csp_lda | 8 | 0.667 | 2.05 | 0.681 | 2.65 |
| csp_lda | 9 | 0.694 | 1.95 | 0.671 | 2.15 |
| csp_lda | mean of maxima | 0.511 | | 0.502 | |
| tangent_space | 1 | 0.755 | 2.25 | 0.764 | 2.55 |
| tangent_space | 2 | 0.352 | 3.75 | 0.356 | 2.65 |
| tangent_space | 3 | 0.759 | 2.05 | 0.759 | 2.35 |
| tangent_space | 4 | 0.500 | 2.25 | 0.514 | 2.35 |
| tangent_space | 5 | 0.245 | 2.15 | 0.264 | 3.75 |
| tangent_space | 6 | 0.296 | 2.15 | 0.329 | 2.75 |
| tangent_space | 7 | 0.736 | 2.15 | 0.722 | 2.75 |
| tangent_space | 8 | 0.708 | 2.05 | 0.699 | 2.45 |
| tangent_space | 9 | 0.625 | 2.15 | 0.606 | 2.65 |
| tangent_space | mean of maxima | 0.553 | | 0.557 | |
| eegnet | 1 | 0.694 | 2.65 | 0.708 | 2.95 |
| eegnet | 2 | 0.269 | 2.85 | 0.236 | 3.65 |
| eegnet | 3 | 0.736 | 1.85 | 0.759 | 2.85 |
| eegnet | 4 | 0.394 | 2.15 | 0.407 | 2.65 |
| eegnet | 5 | 0.380 | 2.35 | 0.380 | 2.85 |
| eegnet | 6 | 0.282 | 2.05 | 0.310 | 2.55 |
| eegnet | 7 | 0.676 | 1.95 | 0.704 | 2.85 |
| eegnet | 8 | 0.667 | 1.85 | 0.667 | 2.65 |
| eegnet | 9 | 0.653 | 2.15 | 0.616 | 2.45 |
| eegnet | mean of maxima | 0.528 | | 0.532 | |

## Headroom (processing time / 100 ms)

| Model | Subject | Median | Max |
| --- | --- | --- | --- |
| csp_lda | 1 | 0.0079 | 0.4020 |
| csp_lda | 2 | 0.0079 | 0.4130 |
| csp_lda | 3 | 0.0079 | 0.0176 |
| csp_lda | 4 | 0.0077 | 0.3449 |
| csp_lda | 5 | 0.0079 | 0.4330 |
| csp_lda | 6 | 0.0080 | 0.0181 |
| csp_lda | 7 | 0.0078 | 0.4278 |
| csp_lda | 8 | 0.0077 | 0.0141 |
| csp_lda | 9 | 0.0079 | 0.4082 |
| csp_lda | pooled | 0.0079 | 0.4330 |
| tangent_space | 1 | 0.0131 | 0.4346 |
| tangent_space | 2 | 0.0130 | 0.4375 |
| tangent_space | 3 | 0.0130 | 0.0284 |
| tangent_space | 4 | 0.0129 | 0.5758 |
| tangent_space | 5 | 0.0130 | 0.0310 |
| tangent_space | 6 | 0.0130 | 0.3835 |
| tangent_space | 7 | 0.0129 | 0.0250 |
| tangent_space | 8 | 0.0129 | 0.3530 |
| tangent_space | 9 | 0.0130 | 0.4134 |
| tangent_space | pooled | 0.0130 | 0.5758 |
| eegnet | 1 | 0.0194 | 0.0394 |
| eegnet | 2 | 0.0185 | 0.0388 |
| eegnet | 3 | 0.0186 | 0.0376 |
| eegnet | 4 | 0.0185 | 0.9488 |
| eegnet | 5 | 0.0185 | 0.0376 |
| eegnet | 6 | 0.0184 | 0.0381 |
| eegnet | 7 | 0.0185 | 0.9568 |
| eegnet | 8 | 0.0186 | 0.0290 |
| eegnet | 9 | 0.0186 | 0.0370 |
| eegnet | pooled | 0.0186 | 0.9568 |
