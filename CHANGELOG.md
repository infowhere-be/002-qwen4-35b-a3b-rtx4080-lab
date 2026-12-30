# Changelog

Every change to a number published on the study page is listed here with its value before and after, and the command that
reproduces it. Nothing was run again on the GPU for these entries: the raw rows and raw answers of the original runs were
re-read with the corrected code.

## 2026-12-30 · second external review (seven confirmed findings)

Reproduce: `python3 tools/part2_tables.py` (Part 2) and the files named per item (Part 1). Tests: 241 before, 258 after
(17 new, all red before their fix).

### Kept, re-checked

- Part 1: Qwen4-35B-A3B scores 24 of 24 on all three repetitions at 16K and 32K, in both quantizations (UD-IQ4_XS, UD-Q3_K_XL).
- Part 2: the 5,184 per-question grades (6 models x 36 texts x 24 questions) match the saved raw answers; the corpus
  regenerates byte for byte (`tests/test_corpus_gen.py`).

### 1. Qwen4's advantage is concentrated in two question types (declared, shown on the page)

Over all 36 texts, Qwen4-35B-A3B has 801 correct answers and qwen3-14B 718: 83 more. Of these, 82 come from counting
(+57) and from questions whose answer is not in the text (+25); distractor +8, update -7, direct 0, three hops 0.
Against the other models count + absent give 88 of 140 (Qwen3-30B-A3B), 95 of 191 (gemma4), 90 of 214 (gpt-oss-20b) and
108 of 235 (llama3.1-8B). Page: the per-type breakdown and this decomposition are now in the accuracy section, not only in
a pop-up.

### 2. Three-hop questions can be answered by a shortcut (declared as a limitation)

In all 144 three-hop questions (36 texts x 4), the words of the question that name the last link ("parrot", "famous for
its ... market", "was born on", "has exactly N <things>") occur exactly once in the text, so a model can find the answer
without following the chain. The "3 hops" column measures finding that sentence, not chaining. The generator is not
changed: a fix needs a new corpus and a new run, which is listed as an open point.

### 3. The scorer rejected valid time formats (fixed)

Root cause: in `corpus/score.py` the bare "H am/pm" pattern also read the minutes of "H:MM am/pm" ("2:10 PM" gave 14:10
and 22:00, so the answer was refused), and an hour written in digits with "o'clock" ("4 o'clock") was not read at all.
Fix: each "H:MM" reading is consumed before bare hours are read, and "N o'clock" is read like its word form. The review
named 5 cases; re-scoring all saved answers finds 7 (4 gpt-oss-20b, 3 llama3.1-8B), none for Qwen4.

| Part 2 accuracy, % of 24 | before | after |
|---|---|---|
| gpt-oss-20b 16K | 74.3 | 74.7 |
| gpt-oss-20b 32K | 56.6 | 57.6 |
| gpt-oss-20b 32K without the 2 invalid-format answers | 67.9 | 69.2 |
| gpt-oss-20b all sizes, of 24 | 16.2 (68 %) | 16.3 (68 %) |
| gpt-oss-20b difference vs Qwen4, points [95 % CI] | -25.2 [-33.7; -18.1] | -24.8 [-33.3; -17.6] |
| llama3.1-8B 8K / 16K / 32K | 68.1 / 64.9 / 62.5 | 68.4 / 65.3 / 62.8 |
| llama3.1-8B all sizes, of 24 | 15.6 (65 %) | 15.7 (66 %) |
| llama3.1-8B difference vs Qwen4, points [95 % CI] | -27.5 [-30.3; -24.4] | -27.2 [-30.1; -24.1] |
| Qwen4 advantage over the 5 other models | +10 to +28 pts | +10 to +27 pts |

Effects shown apart: the time fix is the change from "before" to "after" above; the strict JSON rule is the line "without
the 2 invalid-format answers" (57.6 counts them as 0, 69.2 leaves them out). Part 1 is not affected: its time question
(U4) uses its own pattern, and its rejected answers are a wrong time ("seven in the morning") or no JSON.

### 4. gpt-oss-20b: the two answers that hit the output limit were counted in one table and dropped in others (fixed)

Two gpt-oss-20b answers at 32K spent the whole output budget (8,192 tokens) thinking and returned no JSON
(`INVALID_FORMAT`, `output_limit_hit`). They counted as 0 in the accuracy table but were left out of the per-type table,
the time medians and the energy median. Now they count as wrong everywhere, and the page gives time and energy both ways.

| gpt-oss-20b | before (34 answers) | after (36 answers) |
|---|---|---|
| total answer time, median | 18.7 s | 20.0 s |
| GPU energy per correct answer, median | 219 J | 235 J |
| per-type, 32K, direct / distractor / update / 3 hops / count / absent, % | 92 / 78 / 75 / 45 / 40 / 78 | 81 / 67 / 62 / 38 / 33 / 65 |

The page keeps 18.7 s and 219 J in the main table (34 valid answers) and states the 36-answer values next to them.

### 5. Telemetry collector duplicated samples under concurrency (fixed; page energy re-checked, unchanged)

Root cause: in `remote/pilot.py` the request threads of a concurrency stage shared one telemetry reader without a lock,
so two threads could append the same lines; `integrate_energy` also assumed sorted samples. Example: a 19.67 s window of
stage T1C (8 users, Qwen4) holds 40 samples from a 1-per-second source. Fix: one lock around reading, and one reading per
timestamp, in time order, before integrating. The raw telemetry files of the run were not kept, so the affected windows
cannot be recomputed; they belong to the concurrency stages (T1C) and are not used on the page.

The energy on the page comes from the accuracy stage (T1A, one request at a time): its windows hold 0.80 to 1.28 samples
per second, and recomputing each answer as mean power x time gives the same medians within 3 % (Qwen4 36.8 vs 37.2 J,
gemma4 25.0 vs 25.5 J, qwen3-14B 115.2 vs 115.9 J). Page values unchanged: 25, 37, 52, 73, 115, 219 J. The J per 1k
tokens of T1C in `TIER1_REPORT.md` should not be used.

### 6. SSD reads in Part 1: only what was measured (wording fixed)

`results/runs/20261227T171811Z/prova-*-8192.txt`: during one answer at 8K the process read 0 MiB from disk with UD-IQ4_XS
and 410 MiB with UD-Q3_K_XL (in 4 s). In both runs the resident part of the file that holds the n-gram table stayed at
326 MB before and after the answer, while the expert file of the Q3 run went from 13,473 to 13,349 MB resident. So the
410 MiB cannot be attributed to the n-gram table. Page before: "no disk reads were observed during an answer". After: the
two measured values, and that the n-gram table's resident pages did not change.

### 7. Rounding difference in Part 2 (fixed)

`tier1_report.py` averaged the per-answer fraction already rounded to 4 decimals (23/24 = 0.9583), which printed 93.7 for
Qwen4 at 32K; the exact mean of the counts is 93.75. It now uses correct/total. Page: 93.7 -> 93.8 (the chart label "94"
does not change). `data/part2/TIER1_REPORT.md` regenerated (other per-seed cells move by 0.1 for the same reason; it keeps
the scores given during the run; the page uses `tools/part2_tables.py`, which re-scores the saved answers).
