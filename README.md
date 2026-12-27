# Qwen4-35B-A3B GPU benchmark lab

A self-contained kit to measure how a large Mixture-of-Experts model (Qwen4-35B-A3B, via llama.cpp) behaves on **your own single-GPU Linux server**, and to compare it with smaller models served by Ollama. You run one script from your laptop; everything heavy happens on the server, inside Docker, detached from your SSH session.

## What it measures

1. **Long-context accuracy (needle in a haystack).** The full text of *Pride and Prejudice* (public domain, Project Gutenberg) is cut to 4K / 8K / 16K / 32K tokens, and invented facts are hidden in it. The model answers questions about them. Two suites:
   - `SUITE=easy` (default): 10 invented facts, 10 questions (8 simple, 2 that link facts).
   - `SUITE=hard`: 24 questions in five categories: distractors (D), updated facts (U), 3-hop reasoning (H), counting and order (C), and unanswerable questions where the model must not invent (A).
   Scoring is automatic and deterministic. The same prompt and sampling are used for every model.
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
./qwen4-lab.sh fetch                         # copy the latest run here and build RESUMO.md
./qwen4-lab-stop.sh                          # stop the lab on the server (only its own processes/containers)
```

The benchmark runs detached on the server (`nohup`), so you can close the terminal. Default start is 03:00 with a 07:30 deadline; use `START_AT=now` to start immediately and set `DEADLINE` to suit you.

**Run it with the GPU fully free.** If another process holds VRAM, models are pushed into CPU offload and slow down, which invalidates the comparison. The lab waits in a queue until Ollama has no models loaded, never unloads models it did not load itself, and yields (stops) if another workload takes the GPU; still, stop other GPU jobs before you start.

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
| `QWEN3` | `qwen3:14b` | Ollama model for phase 3 (comparison, quality, long context) |
| `WITH_Q3` | `1` | Also download the UD-Q3_K_XL quant (scenario D) |
| `SPEED_ONLY` | `1` | `1` = needle benchmark and speed only; `0` = also small cases and long-context code review |
| `SUITE` | `easy` | `easy` or `hard` needle suite |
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
| `summarize.py` | Builds `RESUMO.md` from a run folder (works on any run) |
| `build_page_data.py` | Injects a hard-suite run into the study HTML page (optional) |
| `remote/prepare.sh` | Builds the llama.cpp image and downloads the models |
| `remote/diagnose.sh` | Read-only hardware/runtime diagnosis |
| `remote/bench.sh` | The benchmark itself, runs on the server |
| `remote/client.py` | Sends prompts to llama-server or Ollama, scores the answers |
| `remote/needles.py`, `remote/needles_hard.py` | The easy and hard needle suites (invented facts, questions, gold answers) |
| `remote/gen_longctx.py`, `remote/cases/` | Long-context code review bundles and small review cases |
| `remote/Dockerfile`, `remote/smaps.awk` | llama.cpp CUDA build; resident-RAM-per-file proof |

## Results

On the server: `~/qwen4-bench/runs/<UTC timestamp>/` (the newest is named in `~/qwen4-bench/runs/LAST`). After `fetch`: `~/qwen4-bench-logs/runs/<timestamp>/`, with `RESUMO.md` (the summary; the name is kept for compatibility) and the raw data:

`speed.jsonl`, `bench-hard-*.txt` (the exact prompts), `placement-*.txt` and `prova-*.txt` (placement proof; `prova` is the file prefix kept from earlier runs), `server-*.log`, `metrics-*.txt`, `gpu.csv`, `pcie.txt`, `vmstat.txt`, `container-mem.txt`, `load-times.csv`, `vram-after-load.csv`, `windows.csv`, `commands.txt`, `versions.txt`, `flags.txt`, `events.log`, and `longctx.jsonl` / `quality.jsonl` when enabled. Wrapper logs: `~/qwen4-bench-logs/lab-*.log`.

Everything the lab creates on the server lives under `~/qwen4-bench`, in a container named `qwen4-srv` and images named `qwen4-llamacpp:<tag>`. Nothing is installed on the host.
