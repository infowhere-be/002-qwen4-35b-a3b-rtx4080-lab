#!/usr/bin/env bash
# Qwen4-35B-A3B lab on a single NVIDIA GPU server: ONE script from start to finish.
#   1. diagnosis (read-only)  2. llama.cpp build in a container + download of IQ4_XS and Q3_K_XL (~63 GB)
#   3. Qwen4: scenarios A B B2 C E D at the chosen contexts, several runs, with proof of where each part of the model sits
#   4. long context (~13K and ~28K tokens, 5 planted bugs) on Qwen4 IQ4 and Q3   5. the same on the Ollama comparison models
#   6. fetches the results to this machine and builds RESUMO.md
# Why you run it: it writes to the GPU server and occupies the GPU for ~2-3 h (it unloads only models it loaded itself).
# Required: QWEN4_HOST=user@your-gpu-server
# Optional variables: START_AT (HH:MM in LAB_TZ, default 03:00, or "now"), DEADLINE (HH:MM in LAB_TZ or the server zone, default 07:30),
#   SCENARIOS, CONTEXTS ("4096 8192 16384 32768"), RUNS (3), MEM_CAP (auto), QWEN3 (qwen3:14b), WITH_Q3 (1),
#   SPEED_ONLY (1), SUITE (easy|hard), WAIT_MAX_S (1800), LAB_TZ (default: local zone), CONFIRM=y (skip the prompt).
#   "qwen4-lab.sh fetch" only brings back the latest result.
# The lab runs DETACHED on the server (nohup): if SSH drops or you close the terminal, it keeps going.
# GPU rule: it waits in the queue for a free GPU (never unloads models it did not load) and yields if another workload needs the GPU.
set -euo pipefail
{
source "$(dirname "$0")/lib.sh"
SPEED_ONLY="${SPEED_ONLY:-1}"; SCENARIOS="${SCENARIOS:-B OLLAMA C D A}"; START_AT="${START_AT:-03:00}"; DEADLINE="${DEADLINE:-07:30}"; CONTEXTS="${CONTEXTS:-4096 8192 16384 32768}"; RUNS="${RUNS:-3}"
MEM_CAP="${MEM_CAP:-auto}"; QWEN3="${QWEN3:-qwen3:14b}"; WITH_Q3="${WITH_Q3:-1}"
fetch(){ local rd; rd=$(ssh "$HOST" "cat ~/$REMOTE_DIR/runs/LAST"); mkdir -p "$LOCAL_LOGS/runs"
  scp -q -r "$HOST:$rd" "$LOCAL_LOGS/runs/" && ok "copied to $LOCAL_LOGS/runs/$(basename "$rd")"
  python3 -I "$HERE/summarize.py" "$LOCAL_LOGS/runs/$(basename "$rd")" >/dev/null && ok "summary: $LOCAL_LOGS/runs/$(basename "$rd")/RESUMO.md" || warn "summary failed"; }
if [ "${1:-}" = fetch ]; then fetch; exit 0; fi
LOG="$LOCAL_LOGS/lab-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee >(sed 's/\x1b\[[0-9;]*m//g' > "$LOG")) 2>&1
head1 "Qwen4-35B-A3B lab — $(now_local)"
ssh -o BatchMode=yes "$HOST" true && ok "SSH to $HOST" || { fail "SSH to $HOST"; exit 1; }
push_remote && ok "scripts copied to ~/$REMOTE_DIR/scripts"

head1 "1. Diagnosis (read-only)"
ssh "$HOST" "bash ~/$REMOTE_DIR/scripts/diagnose.sh"
AV=$(ssh "$HOST" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo")
FREE=$(ssh "$HOST" "df -BG --output=avail \$HOME | tail -1 | tr -dc 0-9")
[ "$AV" -ge 14 ] && ok "available RAM ${AV} GB" || warn "available RAM only ${AV} GB (container limit: $MEM_CAP)"
[ "$FREE" -ge 80 ] && ok "free disk ${FREE} GB (needs ~73)" || { fail "free disk ${FREE} GB < 80"; exit 1; }

head1 "What will happen on the server"
cat <<TXT
  - Docker image qwen4-llamacpp:$LLAMA_TAG (CUDA 12.8, sm_89); nothing is installed on the host
  - download into ~/$REMOTE_DIR/models: UD-IQ4_XS (32 GB)$( [ "$WITH_Q3" = 1 ] && echo " + UD-Q3_K_XL (31 GB)"); what already exists is reused
  - starts at $START_AT and stops by itself at $DEADLINE (server time)
  - waits in the GPU queue: never unloads models it did not load; if another workload needs the GPU, the lab yields and stops
  - only the qwen4-srv container is created/removed; container RAM: $MEM_CAP (auto = available RAM - 4 GB, max 22); a watchdog kills only it if free RAM < 2 GB
  - BENCHMARK accuracy + speed: a public-domain book (Gutenberg) with 10 invented facts hidden in it;
    the model answers the 10 questions and summarises; 4K/8K/16K/32K tokens; same prompt for every model
  - models: Qwen4-35B (B GPU cache, C MTP, D 3-bit, A CPU only) x Ollama: qwen3:14b phi4:14b gemma4 llama3.1:8b mistral-small:22b
  - Ctrl+C here stops only the lab on the server (or run qwen4-lab-stop.sh)
  - scenarios: $SCENARIOS · contexts: $CONTEXTS · runs: $RUNS · estimated duration: 2-3 h
TXT
{ [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Continue? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }

head1 "2. Preparation"
ssh "$HOST" "bash ~/$REMOTE_DIR/scripts/prepare.sh $LLAMA_TAG $WITH_Q3" && ok "preparation" || { fail "preparation"; exit 1; }

head1 "3-5. Benchmark scheduled on the server (detached from SSH)"
NOW=$(date +%s); TGT=$NOW; [ "$START_AT" = now ] || TGT=$(hhmm_epoch "$START_AT")
[ "$TGT" -le "$NOW" ] && TGT=$(( TGT + 86400 )); DELAY=$(( TGT - NOW ))
[ "$START_AT" = now ] && { TGT=$NOW; DELAY=0; }
CONSOLE="$REMOTE_DIR/runs/console-$(date +%Y%m%d-%H%M%S).log"
ssh "$HOST" "mkdir -p ~/$REMOTE_DIR/runs; nohup setsid bash -c 'sleep $DELAY; LAB_TZ=${LAB_TZ:-} SPEED_ONLY=$SPEED_ONLY SUITE=${SUITE:-easy} DEADLINE=$DEADLINE WAIT_MAX_S=${WAIT_MAX_S:-1800} bash ~/$REMOTE_DIR/scripts/bench.sh $LLAMA_TAG \"$SCENARIOS\" \"$CONTEXTS\" $RUNS $MEM_CAP $QWEN3' > ~/$CONSOLE 2>&1 < /dev/null & echo \$! > ~/$REMOTE_DIR/runs/lab.pid"
ok "scheduled for $(epoch_fmt "$TGT"), deadline $DEADLINE; console on the server: ~/$CONSOLE"
ok "you can close this terminal. Stop: $HERE/qwen4-lab-stop.sh · Results: $HERE/qwen4-lab.sh fetch"
ok "full log: $LOG · end $(now_local)"
}
exit $?
