# Tier 1 report

Battery: tier1-20261228 · nights: 4 · rows: 3550 (valid data rows: 1840) · reference model: qwen4-iq4.
Language of the instructions and of the input text: English (all documents are generated English text). Exploratory: six seeds per comparison; a headline claim needs six more independent seeds, and a comparison still uncertain after twelve is reported as inconclusive.

## Accuracy on new texts

Accuracy = correct answers / 24 questions, mean over seeds of the per-seed mean over scenarios A-E. `n` = scored cells; NA = model context smaller than prompt + output; other statuses are listed in the status table.

| model | 8K acc % (n, NA) | 16K acc % (n, NA) | 32K acc % (n, NA) | all sizes |
|---|---|---|---|---|
| gemma4 | 75.3 (12, 0) | 70.5 (12, 0) | 66.0 (12, 0) | 70.6 (36, 0) |
| gpt-oss-20b | 71.5 (12, 0) | 74.3 (12, 0) | 56.6 (12, 0) | 67.5 (36, 0) |
| llama3.1-8b | 68.1 (12, 0) | 64.9 (12, 0) | 62.5 (12, 0) | 65.2 (36, 0) |
| qwen3-14b-q4 | 85.8 (12, 0) | 82.3 (12, 0) | 81.2 (12, 6) | 83.1 (36, 6) |
| qwen3-30b-a3b | 79.2 (12, 0) | 76.4 (12, 0) | 74.0 (12, 6) | 76.5 (36, 6) |
| qwen4-iq4 | 92.0 (12, 0) | 92.4 (12, 0) | 93.7 (12, 0) | 92.7 (36, 0) |

Paired difference against qwen4-iq4 (percentage points, model minus reference), seed-clustered bootstrap 95 % CI (10,000 resamples of the seeds). Six clusters give a wide interval: the per-seed differences are shown.

| model | size | mean diff | 95 % CI | per seed | verdict |
|---|---|---:|---|---|---|
| gemma4 | 8K | -16.7 | [-19.4, -13.9] | 1001: -12.5, 1002: -18.8, 1003: -14.6, 1004: -20.8, 1005: -20.8, 1006: -12.5 | difference |
| gemma4 | 16K | -21.9 | [-24.7, -18.4] | 1001: -14.6, 1002: -25.0, 1003: -25.0, 1004: -25.0, 1005: -22.9, 1006: -18.8 | difference |
| gemma4 | 32K | -27.8 | [-29.5, -26.0] | 1001: -25.0, 1002: -29.2, 1003: -27.1, 1004: -31.2, 1005: -25.0, 1006: -29.2 | difference |
| gemma4 | all | -22.1 | [-24.2, -19.9] | 1001: -17.4, 1002: -24.3, 1003: -22.2, 1004: -25.7, 1005: -22.9, 1006: -20.1 | difference |
| gpt-oss-20b | 8K | -20.5 | [-30.2, -13.2] | 1001: -20.8, 1002: -8.3, 1003: -20.8, 1004: -12.5, 1005: -43.8, 1006: -16.7 | difference |
| gpt-oss-20b | 16K | -18.1 | [-25.4, -12.2] | 1001: -12.5, 1002: -8.3, 1003: -18.8, 1004: -18.8, 1005: -35.4, 1006: -14.6 | difference |
| gpt-oss-20b | 32K | -37.2 | [-61.1, -22.2] | 1001: -95.8, 1002: -29.2, 1003: -31.2, 1004: -29.2, 1005: -18.8, 1006: -18.8 | difference |
| gpt-oss-20b | all | -25.2 | [-33.7, -18.1] | 1001: -43.1, 1002: -15.3, 1003: -23.6, 1004: -20.1, 1005: -32.6, 1006: -16.7 | difference |
| llama3.1-8b | 8K | -24.0 | [-28.5, -20.1] | 1001: -20.8, 1002: -18.8, 1003: -29.2, 1004: -20.8, 1005: -20.8, 1006: -33.3 | difference |
| llama3.1-8b | 16K | -27.4 | [-32.3, -22.2] | 1001: -16.7, 1002: -25.0, 1003: -29.2, 1004: -27.1, 1005: -37.5, 1006: -29.2 | difference |
| llama3.1-8b | 32K | -31.2 | [-34.4, -28.1] | 1001: -25.0, 1002: -31.2, 1003: -35.4, 1004: -35.4, 1005: -27.1, 1006: -33.3 | difference |
| llama3.1-8b | all | -27.5 | [-30.3, -24.4] | 1001: -20.8, 1002: -25.0, 1003: -31.3, 1004: -27.8, 1005: -28.5, 1006: -31.9 | difference |
| qwen3-14b-q4 | 8K | -6.2 | [-10.4, -2.4] | 1001: -10.4, 1002: -4.2, 1003: -14.6, 1004: +0.0, 1005: -6.2, 1006: -2.1 | difference |
| qwen3-14b-q4 | 16K | -10.1 | [-12.8, -7.6] | 1001: -6.2, 1002: -16.7, 1003: -8.3, 1004: -10.4, 1005: -8.3, 1006: -10.4 | difference |
| qwen3-14b-q4 | 32K | -12.5 | [-15.3, -9.7] | 1001: -8.3, 1002: -14.6, 1003: -18.8, 1004: -12.5, 1005: -12.5, 1006: -8.3 | difference |
| qwen3-14b-q4 | all | -9.6 | [-11.6, -7.8] | 1001: -8.3, 1002: -11.8, 1003: -13.9, 1004: -7.6, 1005: -9.0, 1006: -6.9 | difference |
| qwen3-30b-a3b | 8K | -12.8 | [-16.0, -10.1] | 1001: -10.4, 1002: -8.3, 1003: -18.7, 1004: -10.4, 1005: -12.5, 1006: -16.7 | difference |
| qwen3-30b-a3b | 16K | -16.0 | [-18.1, -14.2] | 1001: -12.5, 1002: -14.6, 1003: -16.7, 1004: -16.7, 1005: -14.6, 1006: -20.8 | difference |
| qwen3-30b-a3b | 32K | -19.8 | [-24.3, -15.6] | 1001: -22.9, 1002: -12.5, 1003: -18.8, 1004: -20.8, 1005: -14.6, 1006: -29.2 | difference |
| qwen3-30b-a3b | all | -16.2 | [-19.0, -13.8] | 1001: -15.3, 1002: -11.8, 1003: -18.1, 1004: -16.0, 1005: -13.9, 1006: -22.2 | difference |

Median GPU joules per correct answer (GPU-only, nvidia-smi power.draw over the request window): gemma4 25, gpt-oss-20b 219, llama3.1-8b 73, qwen3-14b-q4 115, qwen3-30b-a3b 52, qwen4-iq4 37
Hidden (reasoning) tokens, reported apart, gpt-oss-20b: median 2882 hidden, 158 visible; output budget exhausted in 0 of 68 answers.

## Crossover map by condition

Where a condition's winner is not the offloaded MoE, the offload costs something there; where it is, it does not.

### T1A accuracy on new texts

Condition = size, scenario. Medians over reps/seeds. Energy = J per correct answer. Bold = the winner is not qwen4-iq4; the factor is its advantage over qwen4-iq4.

| condition | throughput | TTFT | wall | accuracy | energy |
|---|---|---|---|---|---|
| 16K / A | **gpt-oss-20b** 180 (1.61x ref) | **gemma4** 1.07 (4.16x ref) | **gemma4** 2.88 (2.34x ref) | qwen4-iq4 0.917 (ref) | **gemma4** 28.6 (1.28x ref) |
| 16K / B | **gpt-oss-20b** 180 (1.59x ref) | **gemma4** 1.08 (4.37x ref) | **gemma4** 2.92 (2.40x ref) | qwen4-iq4 0.917 (ref) | **gemma4** 24.8 (1.58x ref) |
| 32K / A | **gpt-oss-20b** 163 (1.48x ref) | **gemma4** 2.24 (4.10x ref) | **gemma4** 4.24 (2.71x ref) | qwen4-iq4 0.958 (ref) | **gemma4** 44 (1.45x ref) |
| 32K / B | **gpt-oss-20b** 164 (1.53x ref) | **gemma4** 2.25 (4.27x ref) | **gemma4** 4.22 (2.87x ref) | qwen4-iq4 0.938 (ref) | **gemma4** 49 (1.31x ref) |
| 8K / A | **gpt-oss-20b** 191 (1.66x ref) | **gemma4** 0.577 (4.40x ref) | **gemma4** 2.34 (2.07x ref) | qwen4-iq4 0.917 (ref) | **gemma4** 17.9 (1.47x ref) |
| 8K / B | **gpt-oss-20b** 191 (1.67x ref) | **gemma4** 0.583 (4.52x ref) | **gemma4** 2.36 (2.09x ref) | qwen4-iq4 0.938 (ref) | **gemma4** 18.1 (1.44x ref) |

### T1B short requests

Condition = input, output tokens. Medians over reps/seeds. Energy = J per 1k tokens. Bold = the winner is not qwen4-iq4; the factor is its advantage over qwen4-iq4.

| condition | throughput | TTFT | wall | accuracy | energy |
|---|---|---|---|---|---|
| in 128 / out 256 | **gpt-oss-20b** 198 (2.82x ref) | **gemma4** 0.036 (30.67x ref) | **gpt-oss-20b** 1.3 (2.82x ref) | - | **gpt-oss-20b** 639 (1.96x ref) |
| in 128 / out 32 | **gpt-oss-20b** 149 (5.63x ref) | **gemma4** 0.04 (22.30x ref) | **gpt-oss-20b** 0.215 (5.63x ref) | - | **gemma4** 593 (5.80x ref) |
| in 2048 / out 256 | **gpt-oss-20b** 166 (2.62x ref) | **gemma4** 0.163 (9.03x ref) | **gpt-oss-20b** 1.54 (2.62x ref) | - | **gpt-oss-20b** 861 (2.00x ref) |
| in 2048 / out 32 | **gemma4** 87.7 (8.62x ref) | **gemma4** 0.156 (17.31x ref) | **gemma4** 0.365 (8.62x ref) | - | **gemma4** 752 (9.07x ref) |
| in 512 / out 256 | **gpt-oss-20b** 189 (3.26x ref) | **gemma4** 0.07 (25.31x ref) | **gpt-oss-20b** 1.36 (3.26x ref) | - | **gemma4** 719 (1.99x ref) |
| in 512 / out 32 | **gpt-oss-20b** 126 (7.16x ref) | **gemma4** 0.064 (22.98x ref) | **gpt-oss-20b** 0.254 (7.16x ref) | - | **gemma4** 611 (6.92x ref) |
| in 8192 / out 256 | **gemma4** 113 (3.04x ref) | **gemma4** 0.497 (8.43x ref) | **gemma4** 2.27 (3.04x ref) | - | **gemma4** 1.21e+03 (2.36x ref) |
| in 8192 / out 32 | **gemma4** 43.1 (7.49x ref) | **gemma4** 0.526 (9.49x ref) | **gemma4** 0.742 (7.49x ref) | - | **gemma4** 1.97e+03 (7.21x ref) |

### T1C concurrency

Condition = concurrency, mixture. Medians over reps/seeds. Energy = J per 1k tokens. Bold = the winner is not qwen4-iq4; the factor is its advantage over qwen4-iq4.

| condition | throughput | TTFT | wall | accuracy | energy |
|---|---|---|---|---|---|
| c=1 / homogeneous | **gpt-oss-20b** 182 (1.90x ref) | **gemma4** 0.164 (5.48x ref) | **gpt-oss-20b** 2.82 (1.90x ref) | - | **gpt-oss-20b** 925 (1.30x ref) |
| c=1 / mixed | **gpt-oss-20b** 181 (1.93x ref) | **gemma4** 0.163 (5.06x ref) | **gpt-oss-20b** 2.82 (1.93x ref) | - | **gpt-oss-20b** 918 (1.31x ref) |
| c=2 / homogeneous | **gemma4** 256 (1.77x ref) | **gemma4** 0.308 (4.86x ref) | **gemma4** 4 (1.77x ref) | - | **gemma4** 596 (1.42x ref) |
| c=2 / mixed | **gemma4** 255 (1.86x ref) | **gemma4** 0.311 (5.58x ref) | **gemma4** 4.01 (1.86x ref) | - | **gemma4** 602 (1.42x ref) |
| c=4 / homogeneous | **gemma4** 389 (2.13x ref) | **gemma4** 0.581 (5.29x ref) | **gemma4** 5.27 (2.13x ref) | - | **gemma4** 335 (1.90x ref) |
| c=4 / mixed | **gemma4** 387 (2.18x ref) | **gemma4** 0.594 (5.64x ref) | **gemma4** 5.29 (2.18x ref) | - | **gemma4** 344 (1.98x ref) |
| c=8 / homogeneous | **gemma4** 564 (10.12x ref) | **gemma4** 1.06 (24.54x ref) | **gemma4** 7.26 (10.11x ref) | - | **gemma4** 233 (4.03x ref) |
| c=8 / mixed | **gemma4** 567 (11.36x ref) | **gemma4** 1.03 (31.18x ref) | **gemma4** 7.22 (11.35x ref) | - | **gemma4** 226 (4.55x ref) |

### T1D MoE cache capacity and load mode

Condition = capacity, mode/workload. Medians over reps/seeds. Energy = J per 1k tokens. Bold = the winner is not qwen4-iq4; the factor is its advantage over qwen4-iq4.

| condition | throughput | TTFT | wall | accuracy | energy |
|---|---|---|---|---|---|
| cap fit / mmap/diverse | **qwen3-30b-a3b** 178 (1.51x ref) | **qwen3-30b-a3b** 0.366 (1.34x ref) | **qwen3-30b-a3b** 8.99 (1.51x ref) | - | **qwen3-30b-a3b** 899 (1.24x ref) |
| cap fit / mmap/homogeneous | **qwen3-30b-a3b** 177 (1.50x ref) | **qwen3-30b-a3b** 0.355 (1.41x ref) | **qwen3-30b-a3b** 9 (1.50x ref) | - | **qwen3-30b-a3b** 888 (1.25x ref) |
| cap fit / none/diverse | **qwen3-30b-a3b** 178 (1.51x ref) | **qwen3-30b-a3b** 0.409 (1.48x ref) | **qwen3-30b-a3b** 9.02 (1.51x ref) | - | **qwen3-30b-a3b** 883 (1.27x ref) |
| cap fit / none/homogeneous | **qwen3-30b-a3b** 178 (1.50x ref) | **qwen3-30b-a3b** 0.41 (1.43x ref) | **qwen3-30b-a3b** 9.03 (1.50x ref) | - | **qwen3-30b-a3b** 893 (1.24x ref) |
| cap p25 / mmap/diverse | qwen4-iq4 79.5 (ref) | **qwen3-30b-a3b** 0.867 (1.27x ref) | qwen4-iq4 20.4 (ref) | - | qwen4-iq4 1.27e+03 (ref) |
| cap p25 / mmap/homogeneous | qwen4-iq4 85.4 (ref) | **qwen3-30b-a3b** 0.863 (1.25x ref) | qwen4-iq4 19 (ref) | - | qwen4-iq4 1.24e+03 (ref) |
| cap p25 / none/diverse | qwen4-iq4 97.5 (ref) | **qwen3-30b-a3b** 0.706 (1.23x ref) | qwen4-iq4 16.6 (ref) | - | **qwen3-30b-a3b** 1.18e+03 (1.03x ref) |
| cap p25 / none/homogeneous | qwen4-iq4 103 (ref) | **qwen3-30b-a3b** 0.733 (1.17x ref) | qwen4-iq4 15.8 (ref) | - | **qwen3-30b-a3b** 1.16e+03 (1.02x ref) |
| cap p50 / mmap/diverse | **qwen3-30b-a3b** 123 (1.25x ref) | **qwen3-30b-a3b** 0.712 (1.19x ref) | **qwen3-30b-a3b** 13.2 (1.25x ref) | - | **qwen3-30b-a3b** 991 (1.20x ref) |
| cap p50 / mmap/homogeneous | **qwen3-30b-a3b** 131 (1.24x ref) | **qwen3-30b-a3b** 0.718 (1.13x ref) | **qwen3-30b-a3b** 12.4 (1.24x ref) | - | **qwen3-30b-a3b** 966 (1.20x ref) |
| cap p50 / none/diverse | **qwen3-30b-a3b** 146 (1.31x ref) | **qwen3-30b-a3b** 0.624 (1.22x ref) | **qwen3-30b-a3b** 11.1 (1.31x ref) | - | **qwen3-30b-a3b** 963 (1.17x ref) |
| cap p50 / none/homogeneous | **qwen3-30b-a3b** 155 (1.38x ref) | **qwen3-30b-a3b** 0.62 (1.17x ref) | **qwen3-30b-a3b** 10.5 (1.37x ref) | - | **qwen3-30b-a3b** 936 (1.21x ref) |
| cap p75 / mmap/diverse | **qwen3-30b-a3b** 167 (1.50x ref) | **qwen3-30b-a3b** 0.521 (1.34x ref) | **qwen3-30b-a3b** 9.7 (1.50x ref) | - | **qwen3-30b-a3b** 926 (1.20x ref) |
| cap p75 / mmap/homogeneous | **qwen3-30b-a3b** 169 (1.47x ref) | **qwen3-30b-a3b** 0.513 (1.37x ref) | **qwen3-30b-a3b** 9.64 (1.46x ref) | - | **qwen3-30b-a3b** 919 (1.21x ref) |
| cap p75 / none/diverse | **qwen3-30b-a3b** 172 (1.48x ref) | **qwen3-30b-a3b** 0.52 (1.33x ref) | **qwen3-30b-a3b** 9.44 (1.47x ref) | - | **qwen3-30b-a3b** 923 (1.20x ref) |
| cap p75 / none/homogeneous | **qwen3-30b-a3b** 172 (1.46x ref) | **qwen3-30b-a3b** 0.509 (1.33x ref) | **qwen3-30b-a3b** 9.47 (1.45x ref) | - | **qwen3-30b-a3b** 927 (1.21x ref) |

### T1E same-model MoE ablation

Condition = placement, workload. Medians over reps/seeds. Energy = J per 1k tokens. Bold = the winner is not gpt-oss-20b; the factor is its advantage over gpt-oss-20b.

| condition | throughput | TTFT | wall | accuracy | energy |
|---|---|---|---|---|---|
| ablation / diverse | gpt-oss-20b 202 (ref) | gpt-oss-20b 0.175 (ref) | gpt-oss-20b 7.79 (ref) | - | gpt-oss-20b 1.02e+03 (ref) |
| ablation / homogeneous | gpt-oss-20b 201 (ref) | gpt-oss-20b 0.172 (ref) | gpt-oss-20b 7.81 (ref) | - | gpt-oss-20b 1.02e+03 (ref) |

Winner-is-not-reference counts (cells of the table x 5 metrics): T1A: 24, T1B: 32, T1C: 32, T1D: 54, T1E: 0

## Statuses

| stage | model | status counts (final cell status) |
|---|---|---|
| T1A | gemma4 | CTX_OVERFLOW: 18, OK: 36 |
| T1A | gpt-oss-20b | CTX_OVERFLOW: 18, INVALID_FORMAT: 2, OK: 34 |
| T1A | llama3.1-8b | CTX_OVERFLOW: 18, OK: 36 |
| T1A | qwen3-14b-q4 | CTX_OVERFLOW: 12, NA_CONTEXT: 6, OK: 36 |
| T1A | qwen3-30b-a3b | CTX_OVERFLOW: 12, NA_CONTEXT: 6, OK: 36 |
| T1A | qwen4-iq4 | CTX_OVERFLOW: 18, OK: 36 |
| T1B | gemma4 | OK: 40 |
| T1B | gpt-oss-20b | OK: 40 |
| T1B | qwen3-14b-q4 | OK: 40 |
| T1B | qwen3-32b-q4 | OK: 40 |
| T1B | qwen4-iq4 | OK: 40 |
| T1C | gemma4 | OK: 40 |
| T1C | gpt-oss-20b | OK: 40 |
| T1C | qwen3-14b-q4 | OK: 40 |
| T1C | qwen3-32b-q4 | EMPTY_OUTPUT: 9, ERROR: 13, OK: 17, SHORT_OUTPUT: 1 |
| T1C | qwen4-iq4 | OK: 40 |
| T1D | qwen3-30b-a3b | OK: 80 |
| T1D | qwen4-iq4 | OK: 80 |
| T1E | gpt-oss-20b | OK: 10 |
| T1E | gpt-oss-20b-offload | OK: 10 |

| stage | planned cells | finished (terminal) | pending |
|---|---:|---:|---:|
| T1A | 324 | 324 | 0 |
| T1B | 200 | 200 | 0 |
| T1C | 160 | 187 | -27 |
| T1D | 160 | 160 | 0 |
| T1E | 20 | 20 | 0 |

## Nights and yielding

| night | run id | start of work | end reason | cells done (total) | pending | yields | request wall minutes |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | tier1-20261228T130920Z | 2026-12-28T13:09:31Z | no night_end row (cut off) | n/a | n/a | 2 | 89.9 |
| 2 | tier1-20261228T150300Z | 2026-12-28T15:03:03Z | BLOCKS_TRIED | 757 | 134 | 0 | 97.0 |
| 3 | tier1-20261228T170431Z | 2026-12-28T17:04:38Z | BLOCKS_TRIED | 757 | 134 | 0 | 0.0 |
| 4 | tier1-20261228T171505Z | 2026-12-28T17:15:10Z | COMPLETE | 891 | 0 | 0 | 6.0 |

UNSTABLE warm-up (prefill rate did not settle within 5 % in 5 conditioning requests): T1C/qwen3-32b-q4/prelude-T1C-2048
