# Qwen4-35B-A3B GPU benchmark lab

A self-contained kit to measure how a large Mixture-of-Experts model (Qwen4-35B-A3B, via llama.cpp) behaves on **your own single-GPU Linux server**, and to compare it with smaller models served by Ollama. You run one script from your laptop; everything heavy happens on the server, inside Docker, detached from your SSH session.

## What it measures

1. **Long-context accuracy (needle in a haystack).** The full text of *Pride and Prejudice* (public domain, Project Gutenberg) is cut to 4K / 8K / 16K / 32K tokens, and invented facts are hidden in it. The model answers questions about them. Two suites:
   - `SUITE=easy` (default): 10 invented facts, 10 questions (8 simple, 2 that link facts).
   - `SUITE=hard`: 24 questions in five categories: distractors (D), updated facts (U), 3-hop reasoning (H), counting and order (C), and unanswerable questions where the model must not invent (A).
   Scoring is automatic and deterministic (no LLM judge). The default scorer is **strict (v2)**: the reply must be one JSON object with exactly the 24 ids and scalar values (no duplicate keys); numbers, dates and times are normalised by type; decoy values, old values, negations and hedged answers ("unknown, probably X") are rejected. The original permissive scorer is kept as `score_v1()` so history can be compared. The same prompt and sampling are used for every model.
2. **Speed.** Prefill tok/s, decode tok/s, time to first token, total time, cold versus warm runs, model load time.
3. **Memory placement.** Where each part of the model really sits (VRAM, RAM, SSD): VRAM per process, resident RAM per GGUF file (from `/proc/<pid>/smaps`), disk reads during an answer, PCIe traffic, swap activity, and whether an Ollama model fits entirely on the GPU.
4. **Long-context code review** (when `SPEED_ONLY=0`): a multi-file bundle with 5 planted bugs, plus small review cases (`remote/cases/`).

Qwen4 scenarios: `A` CPU-only experts, `B` GPU expert cache, `B2` direct-IO variant, `C` B + MTP speculative decoding, `D` the 3-bit quant (UD-Q3_K_XL), `E` fixed-size expert cache. `OLLAMA` runs the comparison models through Ollama.

## Requirements

- A Linux server with an NVIDIA GPU (the Dockerfile builds for compute capability 8.9 / Ada; edit `CMAKE_CUDA_ARCHITECTURES` in `remote/Dockerfile` for other GPUs), Docker, and the NVIDIA container toolkit (`docker run --gpus all` must work).
- About 80 GB of free disk on the server (models ~63 GB + image + book text).
- Enough RAM: ~20 GB available to the container for the IQ4_XS experts (the lab computes a limit; below ~20 GB experts are re-read from the SSD and results are labelled accordingly).
- Ollama on the server, only for the comparison models (`qwen3:14b phi4:14b gemma4:latest llama3.1:8b mistral-small:22b`, pull the ones you want). Without Ollama, drop `OLLAMA` from `SCENARIOS` and set `QWEN3=""`.
- SSH access from your machine (key-based; `ssh -o BatchMode=yes` must work), `scp`, and Python 3 locally for the summary.
- Internet on the server for Docker/GitHub/Hugging Face/Gutenberg downloads.

## Quick start

```bash
export QWEN4_HOST=user@your-gpu-server       # required
./qwen4-lab.sh                               # diagnosis, build, download, schedule (asks y/N; CONFIRM=y skips)
SUITE=hard SCENARIOS="B D OLLAMA" START_AT=now ./qwen4-lab.sh   # example: the 24-question suite, start immediately
./qwen4-lab.sh fetch                         # copy the latest run here and build SUMMARY.md
./qwen4-lab-stop.sh                          # stop the run recorded in LAST on the server (its process group and its labelled container only)
```

The benchmark runs detached on the server (`nohup`), so you can close the terminal. Default start is 03:00 with a 07:30 deadline; use `START_AT=now` to start immediately and set `DEADLINE` to suit you.

**Run it with the GPU fully free.** If another process holds VRAM, models are pushed into CPU offload and slow down, which invalidates the comparison. Before every Qwen4 or Ollama phase the lab takes an NVML inventory (`nvidia-smi --query-compute-apps`). The check is **fail-closed**: if the query fails, or any process that is not the lab's own holds VRAM, the GPU counts as busy and the lab waits in a queue (and also waits while Ollama has models loaded). It never unloads models it did not load itself and yields (stops) if another workload takes the GPU. The inventory is logged before and after every request (`gpu-inventory.log`); a foreign process seen around a Qwen4 request is flagged in `CONTENTION`. Still, stop other GPU jobs before you start. Only one run can exist at a time (a `flock` on the server).

## Environment variables

Wrapper (`qwen4-lab.sh`, local):

| Variable | Default | Meaning |
|---|---|---|
| `QWEN4_HOST` | none, **required** | SSH target, `user@your-gpu-server` |
| `LAB_TZ` | machine's local zone | Time zone for printed times, `START_AT` and `DEADLINE` (e.g. `Europe/Paris`) |
| `START_AT` | `03:00` | `HH:MM` in `LAB_TZ`, or `now` |
| `DEADLINE` | `07:30` | `HH:MM`; the lab skips remaining work after it |
| `SCENARIOS` | `B OLLAMA C D A` | Qwen4 scenarios and `OLLAMA` |
| `CONTEXTS` | `4096 8192 16384 32768` | Context sizes |
| `RUNS` | `3` | Runs per config (run 1 is cold) |
| `MEM_CAP` | `auto` | Container RAM limit (`auto` = available RAM - 4 GB, max 22 GB) |
| `QWEN3` | `qwen3:14b` | Ollama model for phase 3 (comparison, quality, long context). Set it empty (`QWEN3=""`) to skip the phase |
| `WITH_Q3` | `1` | Also download the UD-Q3_K_XL quant (scenario D) |
| `SPEED_ONLY` | `1` | `1` = needle benchmark and speed only; `0` = also small cases and long-context code review |
| `SUITE` | `easy` | `easy` or `hard` needle suite (the confirmation text follows it) |
| `OLLAMA_CTX_HEADROOM` | `1.25` | Ollama `num_ctx` = requested context x this factor (never above the model's own maximum). The text is sized with the Qwen4 tokenizer; other tokenizers yield more tokens, and without headroom the front of the prompt is cut |
| `WAIT_MAX_S` | `1800` | Max wait for a free GPU |
| `LLAMA_TAG` | `b13729` | llama.cpp release to build |
| `CONFIRM` | unset | `y` skips the confirmation prompt (also in `qwen4-lab-stop.sh`) |
| `NO_COLOR` | unset | Disable colours |

Server side (`remote/bench.sh`, exported in the server's environment if you want to change them):

| Variable | Default | Meaning |
|---|---|---|
| `MIN_AVAIL_MB` | `2048` | Watchdog kills the lab container if available RAM stays below this |
| `LONG_CTX` | `32768` | Context for the long-context code review |
| `YIELD_FREE_MIB` | `600` | Yield the GPU when another workload's model is loaded and free VRAM is below this |
| `E_MIB` | `4000` | Cache size for scenario E |
| `OLLAMA_MODELS` | `qwen3:14b phi4:14b gemma4:latest llama3.1:8b mistral-small:22b` | Models of the `OLLAMA` scenario |

## Files

| File | Purpose |
|---|---|
| `qwen4-lab.sh` | The one entry point (also `fetch`) |
| `qwen4-lab-stop.sh` | Stops only the lab's own processes and containers |
| `tier1.json`, `remote/tier1*.py`, `remote/tier1.sh`, `tier1_report.py` | Tier 1 battery (see the Tier 1 section) |
| `lib.sh` | Shared settings, colours, time helpers (sourced) |
| `summarize.py` | Builds `SUMMARY.md` from a run folder (works on any run, old ones included) |
| `tools/build_page_data.py` | Injects a hard-suite run into the study HTML page (optional, see below) |
| `tools/make_manifest.py` | Rebuilds `results/MANIFEST.json` and `results/SHA256SUMS` |
| `tests/` | `python3 -m pytest`: scorer, statuses, summary, GPU inventory, wrapper/stop scripts, published data |
| `remote/prepare.sh` | Builds the llama.cpp image and downloads the models |
| `remote/diagnose.sh` | Read-only hardware/runtime diagnosis |
| `remote/bench.sh` | The benchmark itself, runs on the server |
| `remote/client.py`, `remote/status.py` | Send prompts to llama-server or Ollama, score the answers, record the status of every request |
| `remote/gpu_inventory.sh` | Fail-closed NVML inventory (sourced by `bench.sh`) |
| `remote/needles.py`, `remote/needles_hard.py` | The easy and hard needle suites (invented facts, questions, gold answers) |
| `remote/gen_longctx.py`, `remote/cases/` | Long-context code review bundles and small review cases |
| `remote/Dockerfile`, `remote/smaps.awk` | llama.cpp CUDA build; resident-RAM-per-file proof |

## Method

- **A fixed synthetic set.** One public-domain book and one fixed list of invented facts and questions (hard suite: 24 questions). The text is cut to each context size once, with the Qwen4 tokenizer, and the same prompt is sent to every model.
- **3 deterministic repetitions, seed 42.** The runs repeat the same prompt with the same seed, so they show determinism, not 72 independent samples. Repetition 1 is cold (model just loaded). Conclusions apply to this fixed set only.
- **Stack comparison, not model comparison.** Qwen4 runs on llama.cpp with the expert cache (UD-IQ4_XS and UD-Q3_K_XL dynamic quants); the others run on Ollama with its own quantisations and `think` off. The sampling is the same for all (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5, seed 42), taken from the Qwen model card. This measures what runs on one local machine, not intrinsic model ability.
- **Language.** Instructions, labels and input text are in English.

### Timing definition

"Time for a new prompt, weights loaded" = prompt tokens / prefill tok/s + generated tokens / decode tok/s, both from the runtime's own timings (no network or load time). For llama.cpp it is the median of the warm repeats (`cache_prompt=false`: nothing is reused). For Ollama only the first attempt of a cell is used, because its warm repeats reuse the prompt prefix (prefill about 0.03 s) and its cold wall time includes loading the model; n is therefore 1 per Ollama cell and 2 per llama.cpp cell. `SUMMARY.md` prints n in every row, and `results/timing-per-attempt-20261227T171811Z.csv` has every attempt.

### Request statuses

Every benchmark request is recorded with `requested_ctx`, `num_ctx_used`, `expected_prompt_tokens` (Qwen4 tokenizer), `evaluated_prompt_tokens`, `truncated`, `output_capped` (generation hit `n_predict`), `valid_json`, `valid_schema` and a `status`:

| Status | Meaning |
|---|---|
| `OK` | Evaluated, complete, strict JSON with the 24 ids |
| `TRUNCATED` | The evaluated prompt is below 98 % of the known size (or, size unknown, below 98 % of the Qwen4 size and at most 60 % of the context actually given): the front of the prompt, with the instructions, was cut. Not a measure of the model |
| `NA_CONTEXT` | The model's own maximum context is smaller than the requested one; no request is sent |
| `INVALID_FORMAT` | The answer is not one JSON object with exactly the 24 ids; it still counts, as wrong |
| `TIMEOUT`, `ERROR` | The request did not finish |

`summarize.py` shows the status, not a 0, for `TRUNCATED` and `NA_CONTEXT` cells, and prints the v2 and v1 scores side by side. Old runs without status are classified from their stored numbers.

## Pilot (offloaded MoE against GPU-resident models)

A short, deadline-bounded run that looks for the conditions where an offloaded MoE (Qwen4-35B-A3B, experts in RAM with a GPU cache) loses against models that live entirely on the GPU. It does not replace the lab above; it decides which parts of a bigger battery are worth running. Language: instructions, labels and input text are English.

```bash
export QWEN4_HOST=user@your-gpu-server
START_AT=now DEADLINE=06:00 ./qwen4-lab.sh pilot            # pushes scripts, pilot.json and corpus/, starts detached on the server
PILOT_STAGES="P0 P1" PILOT_MAX_MIN=30 START_AT=now ./qwen4-lab.sh pilot      # a subset, with its own limit
./qwen4-lab.sh pilot-fetch                                   # copies the run and writes PILOT_REPORT.md
./qwen4-lab-stop.sh                                          # stops it (same label/process-group rules as the lab)
```

Files: `remote/pilot.py` (harness, stdlib), `remote/pilot.sh` (server entry: `flock` on the lab lock, own container `qwen4-srv-pilot-<run id>`, cleanup), `pilot.json` (models, flags, stage parameters, thresholds), `pilot_report.py` (decisions), tests in `tests/test_pilot*.py` (mocked llama-server, mocked `nvidia-smi`, no GPU). The corpus documents come from `corpus/out/<doc_id>.json` and the scorer from `corpus/score.py`; without them P5 and P2 are recorded as `NOT_RUN`.

| Stage | What | Requests | Decision (PILOT_REPORT.md) |
|---|---|---:|---|
| P0 | per model: load, one request, placement (VRAM per process, `-ngl`, layers offloaded, MoE cache size from the log), evaluated tokens == expected, no truncation; Qwen3-32B: bisect the largest `-ngl` that loads at the needed context | 5 | PASS / FAIL gate |
| P1 | concurrency 1/2/4 (`-np` = concurrency) x 2 waves, 2K input, fixed 512 output; TTFT, inter-token latency, aggregate tok/s | 70 | a resident model >= 1.15x Qwen4's aggregate tok/s in both waves, or R4/R1 <= 0.75 |
| P4 | prompts of 128 and 512 tokens, 32 output, 2 reps; TTFT and wall time | 20 | resident >= 1.15x faster on TTFT or wall in both reps |
| P3 | Qwen4 only: 2 cache sizes (fitted, half) x `--load-mode` mmap/none x homogeneous/diverse long output x 2 reps; decode tok/s, PCIe rx | 16 | >= 15 % decode change, same direction in both reps |
| P5 | 5 models x 4 new ~8K documents, JSON answers scored by `corpus/score.py` | 20 | >= 5 points paired difference, or a model that fails systematically |
| P2 | Qwen4, gpt-oss-20b, Qwen3-14B x input (homogeneous A / diverse D) x output (one topic / alternating) x 2 seeds, ~8K in, 1,536 out | 24 | >= 10 % difference in both seeds, same direction |

Priority order when time runs out: P0, P1, P4, P3, P5, P2. The run has a hard total limit (`PILOT_MAX_MIN`, default 120, and `DEADLINE`); past it every unfinished cell is written as `NOT_RUN` (reason `DEADLINE`, `GPU_BUSY`, `LOAD_FAILED`, `MODEL_MISSING`, `FLAG_UNSUPPORTED:<flag>`, `NO_CORPUS_DOC`, ...) and the report says `INSUFFICIENT DATA` for what it cannot judge.

Protocol of every timed request: a unique nonce on the first line and `cache_prompt=false` (no prefix reuse); the first request of a fresh server is a separate `cold` row; then conditioning requests (prefill-only) until two consecutive prefill rates differ by at most 5 % (at least 2, at most 5, else the cell is flagged `UNSTABLE`); an NVML free-GPU gate (fail-closed, `gpu_inventory.sh`) before every model load and an inventory logged before and after every request; telemetry at 1 s (`nvidia-smi` power, utilisation, memory, clocks, temperature; `dmon` PCIe rx/tx; `vmstat`) with a window per request. GPU energy is the integral of `power.draw` over the window and is **GPU-only**, reported as joules per 1,000 generated tokens and per correct answer (P5). Same sampling for all models (temperature 0.7, top_p 0.8, top_k 20, seed 42). Reasoning models (gpt-oss-20b): hidden tokens before the final-channel marker are counted separately (`hidden_tokens`, `visible_tokens`) and stay charged to the wall time.

Output on the server: `~/qwen4-bench/runs/pilot-<run id>/` with `pilot.jsonl` (one line per request, wave, probe or verdict), `manifest.json` (config, image, llama.cpp commit, GPU), `commands.txt` (every `docker run`), `server-*.log`, `telemetry-*`, `gpu-inventory.log`, `state.json` (fitted cache size, `-ngl`, residency, reused by later partial runs through `PILOT_STATE`). Only flags listed in `results/runs/20261227T171811Z/flags.txt` (build b13729) are used; a test checks `pilot.json` against that file.

## Tier 1 (the crossover map, resumable over several nights on a shared server)

The pilot found where the offloaded MoE (Qwen4) loses (many simultaneous requests, very short requests, half the cache) and where it wins (accuracy on new 8K texts, offload against dense offload). Tier 1 measures those findings properly and draws the **map of inversions**: for every condition (input, output, concurrency, cache) which model wins on throughput, time to first token, wall time, accuracy and joules per correct answer. Instructions, labels and input text are English. GPU only: every run is on the server, never on the machine that starts it.

```bash
export QWEN4_HOST=user@your-gpu-server
START_AT=01:00 DEADLINE=05:30 ./qwen4-lab.sh tier1       # ONE night; shows the estimate, then runs detached on the server
START_AT=01:00 DEADLINE=05:30 ./qwen4-lab.sh tier1       # the next night: finished cells are skipped, the same command resumes
TIER1_STAGES="T1B T1C" ./qwen4-lab.sh tier1              # a subset of stages
./qwen4-lab.sh tier1-fetch                               # copies every night of the battery, writes TIER1_REPORT.md
./qwen4-lab-stop.sh                                      # stops the night in progress (label and process group, as always)
python3 corpus/gen.py tier1                              # regenerates the 90 Tier 1 documents in corpus/out/ (already generated)
```

| Variable | Default | Meaning |
|---|---|---|
| `START_AT`, `DEADLINE`, `LAB_TZ` | 03:00, 07:30, local | Start and hard end of the night (wall clock in `LAB_TZ`) |
| `TIER1_MAX_MIN` | `270` | Second hard limit: minutes after the start (a 4.5 h window) |
| `TIER1_STAGES` | `T1B T1C T1E T1D T1A` | Stages and their priority order |
| `BATTERY_ID` | `tier1` | Names the battery; its state is `~/qwen4-bench/battery/<id>/state.json`; a new id starts a new battery |
| `MEM_CAP` | auto | Container RAM limit, as for the lab |

### Stages (`tier1.json`)

| Stage | What | Cells | Requests | Est. GPU time |
|---|---|---:|---:|---:|
| T1B | Short requests: 5 models x input 128/512/2K/8K x output 32/256 x 5 reps | 200 | 200 | 38 min |
| T1C | Concurrency 1/2/4/8 (`-np` = concurrency) x homogeneous (same scenario) or mixed (scenarios A-E) x 5 waves; 2K in, 512 out | 200 | 750 | 143 min |
| T1E | Same-model ablation: gpt-oss-20b fully resident against the same weights with experts forced to the CPU (`-cmoe --moe-cache-fit`) x 2 workloads x 5 reps | 20 | 20 | 6 min |
| T1D | MoE cache capacity (fitted, 75, 50, 25 %) x load mode (mmap/none) x 2 workloads (1,536 output) x 5 reps, for qwen4-iq4 and qwen3-30b-a3b | 160 | 160 | 55 min |
| T1A | Accuracy: 9 models x scenarios A-E x 8K/16K/32K x 6 seeds (1001-1006), 24 questions each (original plan; as run on 28 Dec: 6 models x A, B, E, see Part 2 data) | 810 | 810 | 391 min |
| **Total** | | **1,390** | **1,940** | **633 min = 10.5 GPU-h** |

The models: qwen4-iq4, qwen4-q3 (same flags), qwen3-30b-a3b (`-cmoe --moe-cache-fit`, thinking off), gpt-oss-20b, qwen3-14b-q4, qwen3-14b-q8 (its blob is found through the Ollama manifest `library/qwen3/14b-q8_0` at run time; if the manifest or blob is missing the cells are `MODEL_MISSING`), gemma4 (reasoning off), llama3.1-8b, qwen3-32b-q4. T1B, T1C and the offload models use the five pilot models. The design notes say eight accuracy models but list nine; all nine are in the plan.

**How long it takes.** The estimate is computed by `remote/tier1_plan.py` from the pilot's measured durations (model load, prefill and decode rate, wave time, 5-model measured; the other four are extrapolated and marked as such in `tier1.json`), plus a cold request and 2 to 5 conditioning requests per input length, one `-ngl` search per context for the dense offload models, and one extra load per MoE to read its fitted cache size. Packing whole blocks first-fit into night windows of 270 min with a x1.15 allowance for yielding and reloads gives **4 nights**. Largest blocks: concurrency for qwen3-32b (102 min), each accuracy block of two seeds (126-138 min). The two soft spots are qwen3-32b (its accuracy cells alone are ~150 min, and at 16K and 32K fewer layers fit, so it gets slower with context) and the extrapolated models: if they slow down, expect 12-14 GPU-hours and 5 nights. Every night's wrapper run prints the remaining estimate (it subtracts what the battery already finished). Concurrency uses 5 waves; if its estimate exceeds `budget_min` (240) the plan uses 3 and stores that choice in the battery state.

### Rules for a shared server (all in code, all tested without a GPU)

- **Resumable.** `state.json` records every finished cell (`done[cell_id]`), the random seed of the order, the waves chosen, the `-ngl` found per model and context, each model's maximum context, token counts, the fitted cache sizes and the measured residency. A new night loads it and skips what is done. Every row of `tier1.jsonl` has `run_id`, `night`, `battery`, `cell_id` and `attempt`. Only the rows of an attempt that ended in a `cell_done` row are data; a yielded, cut or failed attempt is not (the report applies this rule). `ERROR`, `TIMEOUT`, `LOAD_FAILED` and `NO_NGL_LOADS` become final only after 2 attempts; `MODEL_MISSING`, `YIELDED`, `DEADLINE` and `NO_CORPUS_DOC` never do (the next night tries again).
- **Whole blocks.** The plan is a list of blocks (accuracy: two seeds across all models and sizes; the other stages: one model's share). The order of blocks, models, sizes and cells inside a block is shuffled with `order_seed` (recorded in the state). A night starts a block only when its estimate fits the time left; otherwise it takes the next block that fits, so nights end on block boundaries. A block longer than a night would run until the deadline and resume the next night (no block is that long in the current plan).
- **Yield.** Before every request and every 30 s during a cell, NVML is asked for a foreign compute process (fail-closed) and Ollama `/api/ps` for a loaded model. If either shows up, the cell is recorded `YIELDED` (not a failure), **our** container is removed, and the harness polls every 60 s until the GPU is free, up to the deadline; then the same cell starts again from zero. A load that fails while someone else holds the VRAM is never recorded as a data point (so it cannot poison the `-ngl` search). It never unloads or stops anything it did not start.
- **Deadline and stop.** `DEADLINE` (wall clock in `LAB_TZ`) and `TIER1_MAX_MIN`; on `SIGTERM` or the deadline the night closes with a `night_end` row. One container at a time (`qwen4-srv-tier1-<run id>`, label `qwen4.run=tier1-<run id>`), the same `flock` as the lab, stop by run id.
- **Pilot protocol kept.** A unique nonce first line and `cache_prompt=false` on every timed request; a separate cold request and conditioning (>= 2, <= 5, within 5 %) per server and input length for the timing stages; the NVML gate before every load; telemetry at 1 s; GPU-only energy.

### Context, output budgets and statuses

- **Sizes.** The generated documents are about 9K, 18K and 36K tokens (nominal 8K, 16K, 32K); the allocation is `prompt + output + 512` rounded up to 2,048 and clamped to the model's trained maximum. Each model's trained maximum is read at load; a model whose maximum is below the ~37K tokens of a 32K document gets `NA_CONTEXT` for those cells (which models that touches is known only after their first load).
- **N/A.** After a load the harness reads `n_ctx_train` from `/v1/models` (then `/props`). If `prompt + output budget` exceeds it, the cell is `NA_CONTEXT` with `need_tokens` and `max_ctx` in its row; the token count and the maximum are kept in the state so later cells skip the load. A prompt that does not fit the allocation is `CTX_OVERFLOW`. Nothing is truncated silently (`TRUNCATED` is still checked against the evaluated prompt tokens).
- **Output budget.** 1,024 tokens for the non-reasoning models (the answers need about 260); gpt-oss-20b gets 8,192 with reasoning effort low, its hidden tokens counted by the final-channel marker, kept in `hidden_tokens` and `visible_tokens`, charged to the wall time, and reported apart; an answer that exhausts the budget has `output_limit_hit` and is `INVALID_FORMAT`.
- **Dense offload.** For qwen3-32b-q4 and qwen3-14b-q8 (15.7 GB, does not fit with a context) `-ngl` is searched per context size: the largest value that loads, bisecting from the value found at the next smaller context (a larger context never fits more layers). Results are kept in the state; none that loads gives `NO_NGL_LOADS`.
- **Residency.** Measured, never assumed: the log line `offloaded n/n layers`, else own VRAM >= 90 % of the model file; recorded in a `placement` row at every load.

### Report (`tier1-fetch` writes `TIER1_REPORT.md`)

- **Accuracy table:** per model and size, mean over seeds of the per-seed mean, with the number of scored cells and of `NA_CONTEXT`.
- **Paired differences** against qwen4-iq4 (percentage points, per size and overall): for each seed the mean of (model minus reference) over the cells both have, then a **bootstrap 95 % CI that resamples the seeds** (10,000 resamples). The seed is the cluster, so more cells per seed do not narrow the interval. The six per-seed differences are printed, and an interval that includes 0 is labelled `inconclusive`. Six seeds are exploratory; a headline claim needs six more independent seeds (`seed_blocks` is extended and the same command resumes), and a comparison still uncertain after twelve is reported as inconclusive.
- **Crossover map**, one table per stage: for each condition the winner on throughput, TTFT, wall time, accuracy and energy (J per correct answer for T1A, J per 1,000 tokens elsewhere), with its advantage over the reference in bold when the winner is not the offloaded MoE (the ablation table uses gpt-oss-20b resident as the reference).
- Statuses per stage and model, cells planned/finished/pending, hidden-token summary for gpt-oss-20b, and a table of nights (end reason, cells done, pending, yields, request minutes).

Files: `tier1.json` (models, stages, `perf` for the estimate), `remote/tier1.py` (harness: battery state, yield, blocks, cells), `remote/tier1_plan.py` (plan, order, estimate; `python3 remote/tier1_plan.py estimate --config tier1.json --corpus corpus/out`), `remote/tier1.sh` (server entry: lock, container cleanup), `tier1_report.py`, `corpus/gen.py tier1` (documents), tests in `tests/test_tier1*.py`.

## Results

On the server: `~/qwen4-bench/runs/<UTC timestamp>/` (the newest is named in `~/qwen4-bench/runs/LAST`). After `fetch`: `~/qwen4-bench-logs/runs/<timestamp>/`, with `SUMMARY.md` (the summary; runs fetched earlier have `RESUMO.md`, and `summarize.py` reads those folders too) and the raw data:

`speed.jsonl`, `bench-hard-*.txt` (the exact prompts), `placement-*.txt` and `placement-proof-*.txt` (placement proof; older runs call these `prova-*.txt`, which `summarize.py` still reads), `server-*.log`, `metrics-*.txt`, `gpu.csv`, `gpu-inventory.log`, `pcie.txt`, `vmstat.txt`, `container-mem.txt`, `load-times.csv`, `vram-after-load.csv`, `windows.csv`, `commands.txt`, `versions.txt`, `flags.txt`, `events.log`, and `longctx.jsonl` / `quality.jsonl` when enabled. Wrapper logs: `~/qwen4-bench-logs/lab-*.log`.

Everything the lab creates on the server lives under `~/qwen4-bench`, in one container named `qwen4-srv-<run id>` (Docker label `qwen4.run=<run id>`) and images named `qwen4-llamacpp:<tag>`. Nothing is installed on the host. `qwen4-lab-stop.sh` stops only the run named in `LAST`, by that label and by the run's process group.

### Published data (for audit)

`results/runs/20261227T171811Z/` (RTX 4080 SUPER 16 GB, GPU free: the published run) and `results/runs/20261227T141756Z/` (first hard run, GPU shared with another process of about 5 GB) hold the raw files of both runs: `speed.jsonl` (every attempt with the full answer), `bench-hard-*.txt` (the exact prompts), placement proofs, server logs, `ollama-ps-*.json`, GPU and timing logs, versions and commands. They are copies; the only edit is that the user name and home path were replaced by `<user>` and `/home/<user>`. Some proof files are in Portuguese because the code that wrote them was translated afterwards.

- `results/rescore-v1-v2.csv`: every attempt of both runs scored with v1 and v2.
- `results/timing-per-attempt-20261227T171811Z.csv`, `results/answers-per-question-20261227T171811Z.csv`.
- `results/MANIFEST.json`: run ids, llama.cpp b13729 (commit `a7309679fed956cbe27856a5e013835b8c658db5`), Ollama 0.40.16, model files and byte sizes, the SHA-256 of every file, and the statement that the runs executed code whose scoring and client logic is identical to commit `6d6c454`. `results/SHA256SUMS` verifies them: `cd results && shasum -a 256 -c SHA256SUMS`.
- `results/2026-12-27-free-gpu-RESUMO.md` is the historical summary of the published run, kept unchanged (it predates the status columns).

`tools/build_page_data.py <run dir> <page.html>` regenerates the data block of the study page from such a run folder (every score recomputed with the strict scorer, timings by the definition above, status per cell): `python3 tools/build_page_data.py results/runs/20261227T171811Z my-page.html`.

## Changes after the audit (28/12/2026)

An independent audit of the 27/12 runs led to these changes. No historical file was altered and no run was repeated.

| Finding | Change |
|---|---|
| Permissive scorer | Strict scorer (v2) is the default; `score_v1()` kept; counterexamples and a re-score of the published run are tests (`tests/test_scorer.py`) |
| Truncation shown as 0 | Per-request status; Ollama `num_ctx` headroom; `NA_CONTEXT` for models whose maximum context is too small |
| GPU "free" only checked in Ollama | Fail-closed NVML inventory, logged around every request |
| Container name and stop by prefix | Unique container per run, label, `flock`, stop by label and process group |
| `QWEN3=""` ignored; unquoted ssh arguments | Empty value disables the phase; every value is a positional argument; tests with a mocked ssh |
| Help text fixed at 10 questions; Portuguese leftovers | Text follows the suite; remaining Portuguese translated; `SUMMARY.md`, `placement-proof-*` (old names still read) |
| Raw data and page generator not published | `results/runs/`, manifest, checksums, `tools/build_page_data.py` |

**v1 to v2 score changes.** Of the 126 scored attempts in the two hard runs, v2 changes exactly one question: Mistral-small 22B at 8K answered U2 as "November 2" in all three repetitions of each run, which v1 rejected. Its median goes from 18 to 19 of 24 in the published run (and from 19 to 20 in the first hard run). Qwen4 B and D score 24 of 24 on all three repetitions at 16K and 32K under both scorers. Two further observations: the Mistral 16K and 32K cells and the Phi-4 32K cell are not 0 but `TRUNCATED` and `NA_CONTEXT` (their prompts were cut or exceeded the model's context), and llama3.1 at 16K omitted five keys, so its status is `INVALID_FORMAT` (its score does not change).

## Part 2 data (28 Dec 2026)

The rows behind Part 2 of the study page are in `data/part2/`: `runs/*/tier1.jsonl` (one row per request: model, stage, cell,
status, timings, tokens, GPU power, PCIe, and for the accuracy stage the per-question result), `runs/*/answers/` (each
model's raw answer per document), `TIER1_REPORT.md` and the battery `state.json`. `python3 tools/part2_tables.py` rebuilds
the tables shown on the page (accuracy with and without invalid-format answers, accuracy per question type, per-model
medians on long texts, the same-model expert-offload ablation). It scores every saved answer again with the current
scorer, so a scorer fix reaches the tables without a new run, and also prints where Qwen4's extra correct answers come
from, the three-hop shortcut check and the telemetry check. Changes to published numbers: `CHANGELOG.md`.

The result is exploratory: 6 seeds per comparison (the protocol asks 12 for a headline claim), scenarios A and B only
(C and D were not run, E exceeded the configured context), GPU-only energy.

### Corpus licence

`corpus/gen.py` builds the test documents from English Wikipedia articles (`corpus/sources/`, list and authors in
`corpus/ATTRIBUTION.md`) with invented facts planted in them. The source texts and the generated documents in
`corpus/out/` are licensed **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/), not MIT; the code of this
repository stays MIT.
