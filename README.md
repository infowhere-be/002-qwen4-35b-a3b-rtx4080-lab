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
