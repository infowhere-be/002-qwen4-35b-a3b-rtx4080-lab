#!/usr/bin/env bash
# Qwen4-35B-A3B lab on a single NVIDIA GPU server: ONE script from start to finish.
#   1. diagnosis (read-only)  2. llama.cpp build in a container + download of IQ4_XS and Q3_K_XL (~63 GB)
#   3. Qwen4: scenarios A B B2 C E D at the chosen contexts, several runs, with proof of where each part of the model sits
#   4. long context (~13K and ~28K tokens, 5 planted bugs) on Qwen4 IQ4 and Q3   5. the same on the Ollama comparison models
#   6. fetches the results to this machine and builds SUMMARY.md
# Why you run it: it writes to the GPU server and occupies the GPU for ~2-3 h (it unloads only models it loaded itself).
# Required: QWEN4_HOST=user@your-gpu-server
# Optional variables: START_AT (HH:MM in LAB_TZ, default 03:00, or "now"), DEADLINE (HH:MM in LAB_TZ or the server zone, default 07:30),
#   SCENARIOS, CONTEXTS ("4096 8192 16384 32768"), RUNS (3), MEM_CAP (auto), QWEN3 (qwen3:14b), WITH_Q3 (1),
#   SPEED_ONLY (1), SUITE (easy|hard), WAIT_MAX_S (1800), LAB_TZ (default: local zone), CONFIRM=y (skip the prompt).
#   "qwen4-lab.sh fetch" only brings back the latest result.
#   "qwen4-lab.sh pilot" schedules the pilot (PILOT_STAGES, PILOT_MAX_MIN=120, START_AT, DEADLINE); "pilot-fetch" copies it and writes PILOT_REPORT.md.
#   "qwen4-lab.sh tier1" schedules ONE night of the Tier 1 battery (resumable: run it again each night; TIER1_STAGES, BATTERY_ID=tier1,
#   START_AT, DEADLINE, MEM_CAP, LAB_TZ, TIER1_MAX_MIN=270); "tier1-fetch" copies every night of the battery and writes TIER1_REPORT.md.
# The lab runs DETACHED on the server (nohup): if SSH drops or you close the terminal, it keeps going.
# GPU rule: it waits in the queue for a free GPU (never unloads models it did not load) and yields if another workload needs the GPU.
set -euo pipefail
{
source "$(dirname "$0")/lib.sh"
SPEED_ONLY="${SPEED_ONLY:-1}"; SCENARIOS="${SCENARIOS:-B OLLAMA C D A}"; START_AT="${START_AT:-03:00}"; DEADLINE="${DEADLINE:-07:30}"; CONTEXTS="${CONTEXTS:-4096 8192 16384 32768}"; RUNS="${RUNS:-3}"
MEM_CAP="${MEM_CAP:-auto}"; QWEN3="${QWEN3-qwen3:14b}"; WITH_Q3="${WITH_Q3:-1}"   # QWEN3="" (set but empty) disables the Qwen3 phase
SUITE="${SUITE:-easy}"
fetch(){ local rd; rd=$(ssh "$HOST" "cat ~/$(printf %q "$REMOTE_DIR")/runs/LAST"); mkdir -p "$LOCAL_LOGS/runs"
  scp -q -r "$HOST:$rd" "$LOCAL_LOGS/runs/" && ok "copied to $LOCAL_LOGS/runs/$(basename "$rd")"
  python3 -I "$HERE/summarize.py" "$LOCAL_LOGS/runs/$(basename "$rd")" >/dev/null && ok "summary: $LOCAL_LOGS/runs/$(basename "$rd")/SUMMARY.md" || warn "summary failed"; }
if [ "${1:-}" = fetch ]; then fetch; exit 0; fi
if [ "${1:-}" = pilot-fetch ]; then
  fetch; PD="$LOCAL_LOGS/runs/$(basename "$(ssh "$HOST" "cat ~/$(printf %q "$REMOTE_DIR")/runs/LAST")")"
  python3 -I "$HERE/pilot_report.py" "$PD" && ok "report: $PD/PILOT_REPORT.md" || warn "pilot report failed"; exit 0; fi
if [ "${1:-}" = pilot ]; then
  # Pilot of the offload-vs-resident benchmark (design: README, section "Pilot"). Detached on the server, hard total limit.
  PILOT_STAGES="${PILOT_STAGES:-P0 P1 P4 P3 P5 P2}"; PILOT_MAX_MIN="${PILOT_MAX_MIN:-120}"
  head1 "Pilot — $(now_local)"
  ssh -o BatchMode=yes "$HOST" true && ok "SSH to $HOST" || { fail "SSH to $HOST"; exit 1; }
  push_remote && ok "scripts copied to ~/$REMOTE_DIR/scripts"
  scp -q "$HERE/pilot.json" "$HOST:$REMOTE_DIR/scripts/pilot.json" && ok "pilot.json copied"
  ssh "$HOST" "mkdir -p ~/$(printf %q "$REMOTE_DIR")/corpus/out"
  if [ -d "$HERE/corpus/out" ]; then scp -q -r "$HERE/corpus/out/." "$HOST:$REMOTE_DIR/corpus/out/" && ok "corpus documents copied"; else warn "corpus/out not found: P5 and P2 will be NOT_RUN"; fi
  for f in "$HERE"/corpus/*.py; do [ -f "$f" ] && scp -q "$f" "$HOST:$REMOTE_DIR/corpus/"; done
  cat <<TXT
  - stages (priority order): $PILOT_STAGES · hard limit: $PILOT_MAX_MIN min of wall clock, deadline $DEADLINE (server or LAB_TZ clock)
  - starts at $START_AT; one llama-server container at a time (qwen4-srv-pilot-<run id>); waits for a free GPU (NVML, fail-closed), never unloads anything it did not load
  - unfinished cells are recorded as NOT_RUN; results: ~/$REMOTE_DIR/runs/pilot-<run id>/pilot.jsonl; stop: $HERE/qwen4-lab-stop.sh
TXT
  { [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Continue? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }
  NOW=$(date +%s); TGT=$NOW; [ "$START_AT" = now ] || TGT=$(hhmm_epoch "$START_AT")
  [ "$TGT" -le "$NOW" ] && TGT=$(( TGT + 86400 )); DELAY=$(( TGT - NOW )); [ "$START_AT" = now ] && { TGT=$NOW; DELAY=0; }
  RUN_ID=$(date -u +%Y%m%dT%H%M%SZ); CONSOLE="$REMOTE_DIR/runs/console-pilot-$RUN_ID.log"
  INNER='RD="$HOME/$2/runs/$1"; mkdir -p "$RD"; echo "$RD" > "$HOME/$2/runs/LAST"; echo $$ > "$RD/lab.pgid"; sleep "$3"; export RUN_ID="${1#pilot-}" LAB_TZ="$4" DEADLINE="$5" PILOT_MAX_MIN="$6" PILOT_STAGES="$7" MEM_CAP="$8"; bash "$HOME/$2/scripts/pilot.sh"'
  REMOTE_CMD=$(printf '%q ' nohup setsid bash -c "$INNER" _ "pilot-$RUN_ID" "$REMOTE_DIR" "$DELAY" "${LAB_TZ:-}" "$DEADLINE" "$PILOT_MAX_MIN" "$PILOT_STAGES" "${MEM_CAP:-}")
  ssh "$HOST" "mkdir -p ~/$(printf %q "$REMOTE_DIR")/runs; $REMOTE_CMD > ~/$(printf %q "$CONSOLE") 2>&1 < /dev/null &"
  ok "pilot scheduled for $(epoch_fmt "$TGT"); run id pilot-$RUN_ID; console on the server: ~/$CONSOLE"
  ok "results: $HERE/qwen4-lab.sh pilot-fetch (copies the run and writes PILOT_REPORT.md)"; exit 0; fi
if [ "${1:-}" = tier1-fetch ]; then
  BATTERY_ID="${BATTERY_ID:-tier1}"; mkdir -p "$LOCAL_LOGS/runs" "$LOCAL_LOGS/battery/$BATTERY_ID"
  RUNS=$(ssh "$HOST" "$(printf '%q ' bash -c 'cd "$HOME/$1/runs" 2>/dev/null && { grep -l -F "\"battery_id\": \"$2\"" tier1-*/battery.json 2>/dev/null | xargs -r -n1 dirname; }' _ "$REMOTE_DIR" "$BATTERY_ID")") || true
  [ -n "$RUNS" ] || { fail "no run of battery $BATTERY_ID on the server"; exit 1; }
  for d in $RUNS; do scp -q -r "$HOST:$REMOTE_DIR/runs/$d" "$LOCAL_LOGS/runs/" && ok "copied $d"; done
  scp -q "$HOST:$REMOTE_DIR/battery/$BATTERY_ID/state.json" "$LOCAL_LOGS/battery/$BATTERY_ID/state.json" && ok "battery state copied"
  ARGS=(); for d in $RUNS; do ARGS+=("$LOCAL_LOGS/runs/$d"); done
  python3 -I "$HERE/tier1_report.py" --out "$LOCAL_LOGS/battery/$BATTERY_ID" --state "$LOCAL_LOGS/battery/$BATTERY_ID/state.json" "${ARGS[@]}" \
    && ok "report: $LOCAL_LOGS/battery/$BATTERY_ID/TIER1_REPORT.md" || warn "tier1 report failed"; exit 0; fi
if [ "${1:-}" = tier1 ]; then
  # One night of the Tier 1 battery (design: README, section "Tier 1"). Resumable: finished cells are skipped, so run it again each night.
  TIER1_STAGES="${TIER1_STAGES:-}"; TIER1_MAX_MIN="${TIER1_MAX_MIN:-270}"; BATTERY_ID="${BATTERY_ID:-tier1}"
  head1 "Tier 1 night — $(now_local)"
  ssh -o BatchMode=yes "$HOST" true && ok "SSH to $HOST" || { fail "SSH to $HOST"; exit 1; }
  push_remote && ok "scripts copied to ~/$REMOTE_DIR/scripts"
  scp -q "$HERE/tier1.json" "$HOST:$REMOTE_DIR/scripts/tier1.json" && ok "tier1.json copied"
  ssh "$HOST" "mkdir -p ~/$(printf %q "$REMOTE_DIR")/corpus/out ~/$(printf %q "$REMOTE_DIR")/battery/$(printf %q "$BATTERY_ID")"
  if [ -d "$HERE/corpus/out" ]; then scp -q -r "$HERE/corpus/out/." "$HOST:$REMOTE_DIR/corpus/out/" && ok "corpus documents copied"; else warn "corpus/out not found: accuracy cells will wait (NO_CORPUS_DOC)"; fi
  for f in "$HERE"/corpus/*.py; do [ -f "$f" ] && scp -q "$f" "$HOST:$REMOTE_DIR/corpus/"; done
  DONE_FILE="$(mktemp)"; scp -q "$HOST:$REMOTE_DIR/battery/$BATTERY_ID/state.json" "$DONE_FILE" 2>/dev/null || echo '{}' > "$DONE_FILE"
  EST=$(python3 -I "$HERE/remote/tier1_plan.py" estimate --config "$HERE/tier1.json" --corpus "$HERE/corpus/out" --stages "$TIER1_STAGES" --done "$DONE_FILE" 2>&1 || true); rm -f "$DONE_FILE"
  head1 "What will happen on the server"
  cat <<TXT
  - ONE night window of battery "$BATTERY_ID": stages (priority order) ${TIER1_STAGES:-T1B T1C T1E T1D T1A} · starts $START_AT · deadline $DEADLINE (server or LAB_TZ clock) · cap $TIER1_MAX_MIN min
  - resumable: cells finished in earlier nights are skipped (state: ~/$REMOTE_DIR/battery/$BATTERY_ID/state.json); a night starts only blocks that fit the time left
  - shared server: before every request and every 30 s it checks NVML and Ollama /api/ps; if another workload shows up it removes ITS OWN container, waits (polls every 60 s) and resumes when the GPU is free
  - one container at a time (qwen4-srv-tier1-<run id>), lock shared with the lab; it never unloads or touches anything it did not start; stop: $HERE/qwen4-lab-stop.sh
  - GPU time still to run for this selection (estimate; measured pilot speeds for 5 models, extrapolated for the others):
TXT
  printf '%s\n' "$EST" | sed 's/^/    /'
  { [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Continue? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }
  NOW=$(date +%s); TGT=$NOW; [ "$START_AT" = now ] || TGT=$(hhmm_epoch "$START_AT")
  [ "$TGT" -le "$NOW" ] && TGT=$(( TGT + 86400 )); DELAY=$(( TGT - NOW )); [ "$START_AT" = now ] && { TGT=$NOW; DELAY=0; }
  RUN_ID=$(date -u +%Y%m%dT%H%M%SZ); CONSOLE="$REMOTE_DIR/runs/console-tier1-$RUN_ID.log"
  INNER='RD="$HOME/$2/runs/$1"; mkdir -p "$RD"; echo "$RD" > "$HOME/$2/runs/LAST"; echo $$ > "$RD/lab.pgid"; sleep "$3"; export RUN_ID="${1#tier1-}" LAB_TZ="$4" DEADLINE="$5" TIER1_MAX_MIN="$6" TIER1_STAGES="$7" MEM_CAP="$8" BATTERY_ID="$9"; bash "$HOME/$2/scripts/tier1.sh"'
  REMOTE_CMD=$(printf '%q ' nohup setsid bash -c "$INNER" _ "tier1-$RUN_ID" "$REMOTE_DIR" "$DELAY" "${LAB_TZ:-}" "$DEADLINE" "$TIER1_MAX_MIN" "$TIER1_STAGES" "${MEM_CAP:-}" "$BATTERY_ID")
  ssh "$HOST" "mkdir -p ~/$(printf %q "$REMOTE_DIR")/runs; $REMOTE_CMD > ~/$(printf %q "$CONSOLE") 2>&1 < /dev/null &"
  ok "night scheduled for $(epoch_fmt "$TGT"); run id tier1-$RUN_ID; console on the server: ~/$CONSOLE"
  ok "run the same command again each night; results: $HERE/qwen4-lab.sh tier1-fetch (all nights, writes TIER1_REPORT.md)"; exit 0; fi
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

if [ "$SUITE" = hard ]; then SUITE_TXT="suite hard: 24 questions (distractors, updated facts, 3-hop, counting, unanswerable), strict automatic scoring"
else SUITE_TXT="suite easy: 10 invented facts, 10 questions, plus a summary"; fi
head1 "What will happen on the server"
cat <<TXT
  - Docker image qwen4-llamacpp:$LLAMA_TAG (CUDA 12.8, sm_89); nothing is installed on the host
  - download into ~/$REMOTE_DIR/models: UD-IQ4_XS (32 GB)$( [ "$WITH_Q3" = 1 ] && echo " + UD-Q3_K_XL (31 GB)"); what already exists is reused
  - starts at $START_AT and stops by itself at $DEADLINE (server time)
  - waits in the GPU queue: never unloads models it did not load; if another workload needs the GPU, the lab yields and stops
  - only one container named qwen4-srv-<run id> (label qwen4.run) is created/removed; one run at a time (flock); container RAM: $MEM_CAP (auto = available RAM - 4 GB, max 22); a watchdog kills only it if free RAM < 2 GB
  - BENCHMARK accuracy + speed: a public-domain book (Gutenberg) with invented facts hidden in it; $SUITE_TXT;
    $CONTEXTS tokens; same prompt for every model
  - models: Qwen4-35B-A3B (B GPU cache, C MTP, D 3-bit, A CPU only) x Ollama: qwen3:14b phi4:14b gemma4 llama3.1:8b mistral-small:22b
  - Ctrl+C here stops only the lab on the server (or run qwen4-lab-stop.sh)
  - scenarios: $SCENARIOS · contexts: $CONTEXTS · runs: $RUNS · estimated duration: 2-3 h
TXT
{ [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Continue? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }

head1 "2. Preparation"
ssh "$HOST" "bash ~/$REMOTE_DIR/scripts/prepare.sh $(printf %q "$LLAMA_TAG") $(printf %q "$WITH_Q3")" && ok "preparation" || { fail "preparation"; exit 1; }

head1 "3-5. Benchmark scheduled on the server (detached from SSH)"
NOW=$(date +%s); TGT=$NOW; [ "$START_AT" = now ] || TGT=$(hhmm_epoch "$START_AT")
[ "$TGT" -le "$NOW" ] && TGT=$(( TGT + 86400 )); DELAY=$(( TGT - NOW ))
[ "$START_AT" = now ] && { TGT=$NOW; DELAY=0; }
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
CONSOLE="$REMOTE_DIR/runs/console-$RUN_ID.log"
# The script that runs on the server takes every value as a positional argument: nothing is spliced into shell text, so an
# empty value (QWEN3="") or a value with spaces (SCENARIOS) arrives intact. printf %q quotes each word once for the remote shell.
INNER='RD="$HOME/$2/runs/$1"; mkdir -p "$RD"; echo "$RD" > "$HOME/$2/runs/LAST"; echo $$ > "$RD/lab.pgid"; sleep "$3"; export RUN_ID="$1" LAB_TZ="$4" SPEED_ONLY="$5" SUITE="$6" DEADLINE="$7" WAIT_MAX_S="$8"; [ -z "$9" ] || export OLLAMA_CTX_HEADROOM="$9"; B="$HOME/$2/scripts/bench.sh"; shift 9; bash "$B" "$@"'
REMOTE_CMD=$(printf '%q ' nohup setsid bash -c "$INNER" _ "$RUN_ID" "$REMOTE_DIR" "$DELAY" "${LAB_TZ:-}" "$SPEED_ONLY" "$SUITE" "$DEADLINE" "${WAIT_MAX_S:-1800}" "${OLLAMA_CTX_HEADROOM:-}" \
  "$LLAMA_TAG" "$SCENARIOS" "$CONTEXTS" "$RUNS" "$MEM_CAP" "$QWEN3")
ssh "$HOST" "mkdir -p ~/$(printf %q "$REMOTE_DIR")/runs; $REMOTE_CMD > ~/$(printf %q "$CONSOLE") 2>&1 < /dev/null &"
ok "scheduled for $(epoch_fmt "$TGT"), deadline $DEADLINE; run id $RUN_ID; console on the server: ~/$CONSOLE"
ok "you can close this terminal. Stop: $HERE/qwen4-lab-stop.sh · Results: $HERE/qwen4-lab.sh fetch"
ok "full log: $LOG · end $(now_local)"
}
exit $?
