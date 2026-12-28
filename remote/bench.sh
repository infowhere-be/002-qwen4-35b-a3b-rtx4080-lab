#!/usr/bin/env bash
# Qwen4-35B-A3B lab on the GPU server. Touches ONLY its own container (qwen4-srv-<RUN_ID>, label qwen4.run=<RUN_ID>);
# Ollama is used as a client (comparison models) and only models the lab itself loaded are unloaded with keep_alive=0;
# Ollama is never stopped. One run at a time (flock). The GPU is "free" only when NVML lists no foreign process.
# Usage: bench.sh <tag> "<scenarios>" "<contexts>" <runs> <mem_cap> <qwen3_model>
set -euo pipefail
{
TAG="$1"; SCENARIOS="$2"; CONTEXTS="$3"; RUNS="$4"; MEM_CAP="$5"; QWEN3="$6"
B="$HOME/qwen4-bench"; S_DIR="$B/scripts"; IMG="qwen4-llamacpp:$TAG"; PORT=18099
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"; NAME="qwen4-srv-$RUN_ID"; RUN="$B/runs/$RUN_ID"
mkdir -p "$B/runs"
exec 9>"$B/runs/.lock"; flock -n 9 || { echo "FAIL: another lab run holds $B/runs/.lock (one run at a time)"; exit 4; }
mkdir -p "$RUN"; echo "$RUN" > "$B/runs/LAST"; echo "$$" > "$RUN/bench.pid"; ps -o pgid= -p $$ | tr -d ' ' > "$RUN/bench.pgid"
. "$S_DIR/gpu_inventory.sh"
MIN_AVAIL_MB="${MIN_AVAIL_MB:-2048}"; LONG_CTX="${LONG_CTX:-32768}"
tz_date(){ if [ -n "${LAB_TZ:-}" ]; then TZ="$LAB_TZ" date "$@"; else date "$@"; fi; }   # LAB_TZ unset/empty = server local zone
DEADLINE_EPOCH=""; [ -n "${DEADLINE:-}" ] && DEADLINE_EPOCH=$(tz_date -d "$(tz_date +%F) $DEADLINE" +%s)
[ -n "$DEADLINE_EPOCH" ] && [ "$DEADLINE_EPOCH" -lt "$(date +%s)" ] && DEADLINE_EPOCH=$(( DEADLINE_EPOCH + 86400 ))
late(){ [ -n "$DEADLINE_EPOCH" ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; }
if [ "$MEM_CAP" = auto ]; then   # experts (~17-19 GB) must fit, or they are re-read from the SSD at ~1 GB/s (measured on the reference run)
  AVG=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); CAPG=$(( AVG - 4 )); [ "$CAPG" -gt 22 ] && CAPG=22
  [ "$CAPG" -ge 12 ] || { echo "FAIL available RAM ${AVG} GB: limit would be ${CAPG} GB (< 12)"; exit 1; }
  MEM_CAP="${CAPG}g"; echo "container RAM limit: $MEM_CAP (available ${AVG} GB, margin 4 GB)"
  [ "$CAPG" -lt 20 ] && echo "WARN: ${CAPG} GB < ~20 GB of IQ4_XS: part of the experts will be re-read from the SSD (the result counts as 'experts on SSD')"
fi
M4=$(ls "$B"/models/UD-IQ4_XS/*00001-of-*.gguf 2>/dev/null | head -1 || true)
M3=$(ls "$B"/models/UD-Q3_K_XL/*00001-of-*.gguf 2>/dev/null | head -1 || true)
HELP=$(docker run --rm --gpus all "$IMG" --help 2>&1 || true)
has(){ grep -q -e "$1" <<<"$HELP"; }
grep -q -e "--ctx-size" <<<"$HELP" || { echo "FAIL: llama-server --help did not answer (without flags the scenarios would be skipped):"; echo "$HELP" | tail -5; exit 1; }
log(){ echo "[$(tz_date +%H:%M:%S)] $*" | tee -a "$RUN/events.log"; }
cli(){ python3 "$S_DIR/client.py" "$@" --bundle-dir "$RUN" 2>&1 | tee -a "$RUN/events.log"; }
ollama_models(){ curl -s localhost:11434/api/ps | python3 -c 'import sys,json;print(" ".join(x["name"] for x in json.load(sys.stdin).get("models",[])))'; }
own_pids(){ docker inspect -f '{{.State.Pid}}' "$NAME" 2>/dev/null || true; }
# Shared GPU rule: queue, never preempt. The lab WAITS until no other workload has a model on the GPU (Ollama) AND NVML
# lists no foreign process holding VRAM (fail-closed: a failing query means busy); it never unloads anything it did not load.
wait_gpu_free(){ local waited=0 m f
  while m=$(ollama_models); f=$(gpu_foreign "$(own_pids)") && busy_nvml=1 || busy_nvml=0; [ -n "$m" ] || [ "$busy_nvml" = 1 ]; do
    [ "$waited" -ge "${WAIT_MAX_S:-1800}" ] && { log "GPU busy (Ollama: ${m:-none}; NVML: $(echo "$f" | tr '\n' ';')) for ${waited}s: giving up (nothing was unloaded)"; return 1; }
    [ $(( waited % 300 )) -eq 0 ] && log "GPU in use by another workload (Ollama: ${m:-none}; NVML: $(echo "$f" | tr '\n' ';')): waiting in the queue (${waited}s)"
    sleep 15; waited=$(( waited + 15 ))
  done; log "GPU free of other workloads (Ollama has no models loaded, NVML lists no foreign process)"; }
# inventory of GPU processes around every request, kept in the run folder; a foreign process during a Qwen4 request is flagged
inv_log(){ { echo "== $1 $(date -u +%FT%TZ) ${*:2}"; gpu_inventory || echo "(NVML query failed)"; } >> "$RUN/gpu-inventory.log"; }
cli_req(){ local rc=0 f; inv_log before "$@"; cli "$@" || rc=$?; inv_log after "$@"
  if [[ " $* " == *" --backend llama "* ]] && f=$(gpu_foreign "$(own_pids)"); then
    log "WARN: a foreign GPU process was present around this request ($(echo "$f" | tr '\n' ';')): the row is not a free-GPU measurement"
    echo "$(date -u +%T) $* :: $f" >> "$RUN/CONTENTION"; fi
  return $rc; }

MON=()
cleanup(){ for p in "${MON[@]:-}"; do kill "$p" 2>/dev/null || true; done; docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT; trap "exit 130" INT HUP TERM

# ---- preconditions ---------------------------------------------------------
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "FAIL image $IMG does not exist"; exit 1; }
[ -n "$M4" ] || { echo "FAIL model UD-IQ4_XS not found"; exit 1; }
if ss -ltn | grep -q ":$PORT "; then echo "FAIL port $PORT is in use"; exit 1; fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
{ echo "llama.cpp $TAG commit $(docker run --rm --entrypoint cat "$IMG" /LLAMA_COMMIT)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
  echo "ollama $(curl -s localhost:11434/api/version)"; ls -la "$B"/models/*/; } > "$RUN/versions.txt"
grep -E -- '--moe-cache|-cmoe|--load-mode|--lazy|--spec-type|--reasoning|--flash-attn|--cache-type' <<<"$HELP" > "$RUN/flags.txt" || true
TEXT="$B/text/pride-and-prejudice.txt"
if [ ! -s "$TEXT" ]; then mkdir -p "$B/text"; curl -fsSL https://www.gutenberg.org/cache/epub/1342/pg1342.txt -o "$TEXT" && echo "text downloaded: $(wc -c < "$TEXT") bytes"; fi
[ -s "$TEXT" ] || { echo "FAIL: test text not downloaded"; exit 1; }
TXT_ARG=""; [ "${SPEED_ONLY:-0}" = 1 ] && TXT_ARG="--text $TEXT --n-predict 700 --suite ${SUITE:-easy}"
OLLAMA_MODELS="${OLLAMA_MODELS:-qwen3:14b phi4:14b gemma4:latest llama3.1:8b mistral-small:22b}"
[ "${SPEED_ONLY:-0}" = 1 ] || for c in 44000:lc16k 92000:lc32k; do python3 "$S_DIR/gen_longctx.py" "${c%%:*}" "$RUN/${c##*:}" | tee -a "$RUN/events.log"; done

# ---- monitors (whole run) -----------------------------------------------------
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,power.draw --format=csv -lms 500 > "$RUN/gpu.csv" & MON+=($!)
nvidia-smi dmon -s t -d 1 -o T > "$RUN/pcie.txt" 2>/dev/null & MON+=($!)          # PCIe rx/tx MB/s: experts uploaded to the GPU
vmstat -n -t 1 > "$RUN/vmstat.txt" & MON+=($!)                                      # swap si/so, disk bi/bo
( while true; do echo "$(date -u +%T) $(curl -s localhost:11434/api/ps | tr -d '\n' | cut -c1-400)"; sleep 10; done ) > "$RUN/ollama-ps.txt" & MON+=($!)
( while true; do s=$(docker stats --no-stream --format '{{.MemUsage}} {{.CPUPerc}}' "$NAME" 2>/dev/null || true); [ -n "$s" ] && echo "$(date '+%F %T') $s"; sleep 2; done ) > "$RUN/container-mem.txt" & MON+=($!)
( prev=$(awk '/pswpin/{print $2}' /proc/vmstat); bad=0
  while true; do sleep 2
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); cur=$(awk '/pswpin/{print $2}' /proc/vmstat)
    si=$(( (cur-prev)*4/1024/2 )); prev=$cur
    if [ "$av" -lt "$MIN_AVAIL_MB" ] || [ "$si" -gt 20 ]; then bad=$((bad+1)); else bad=0; fi
    # yield only on real contention: another workload's model is loaded AND the GPU is almost full (a 2 GB model can share)
    if [ ! -f "$RUN/PHASE3" ] && docker ps -q --filter "name=^$NAME$" | grep -q . && [ -n "$(ollama_models)" ] \
       && [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "${YIELD_FREE_MIB:-600}" ]; then
      echo "$(date -u +%T) YIELD another workload loaded: $(ollama_models)" | tee -a "$RUN/YIELD"; docker kill "$NAME" >/dev/null 2>&1 || true; fi
    if [ "$bad" -ge 3 ]; then echo "$(date -u +%T) ABORT MemAvailable=${av}MB swapin=${si}MB/s" | tee -a "$RUN/ABORT"; docker kill "$NAME" >/dev/null 2>&1 || true; bad=0; fi
  done ) & MON+=($!)

# ---- flags (only what this build supports) ----------------------------------
common(){ local f="-ngl 999 -c $1 -np 1 -t 8 --host 127.0.0.1 --port $PORT --metrics --jinja -ot per_layer_token_embd=CPU"
  has '--flash-attn' && f+=" -fa on"; has '--reasoning' && f+=" --reasoning off"; has '--lazy-mode' && f+=" --lazy-mode on"; echo "$f"; }
mm(){ has '--load-mode' && echo "--load-mode mmap"; }
flags_for(){ case "$1" in
  A)  echo "-cmoe $(mm)";;
  B)  has '--moe-cache-fit' && echo "-cmoe --moe-cache-fit $(mm)" || echo SKIP;;
  B2) { has '--moe-cache-fit' && grep -qE '(^|[^a-z])dio([^a-z]|$)' <<<"$HELP"; } && echo "-cmoe --moe-cache-fit --load-mode dio" || echo SKIP;;
  C)  { has '--moe-cache-fit' && has '--spec-type'; } && echo "-cmoe --moe-cache-fit $(mm) --spec-type draft-mtp --spec-draft-n-max 2" || echo SKIP;;
  E)  has '--moe-cache-mib' && echo "-cmoe --moe-cache-mib ${E_MIB:-4000} $(mm)" || echo SKIP;;
  D)  { [ -n "$M3" ] && has '--moe-cache-fit'; } && echo "-cmoe --moe-cache-fit $(mm)" || echo SKIP;;
  esac; }
model_for(){ [ "$1" = D ] && echo "$M3" || echo "$M4"; }

start_server(){ # label ctx model flags
  local t0 t1; t0=$(date +%s.%N); echo "$1,$2,start,$(date '+%F %T')" >> "$RUN/windows.csv"
  docker run -d --name "$NAME" --label "qwen4.run=$RUN_ID" --gpus all --network host --memory "$MEM_CAP" --memory-swap "$MEM_CAP" --ulimit memlock=-1:-1 \
    -v "$B/models:/models:ro" -v "$S_DIR:/lab:ro" "$IMG" -m "/models/${3#$B/models/}" $(common "$2") $4 >/dev/null
  for _ in $(seq 1 2400); do
    if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then t1=$(date +%s.%N)
      log "$1 ctx=$2 loaded in $(awk "BEGIN{printf \"%.1f\",$t1-$t0}") s"; echo "$1,$2,$(awk "BEGIN{printf \"%.1f\",$t1-$t0}")" >> "$RUN/load-times.csv"
      echo "$1,$2,$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> "$RUN/vram-after-load.csv"; return 0; fi
    docker ps -q --filter "name=^$NAME$" | grep -q . || { log "$1 ctx=$2 FAIL: server exited while loading"; return 1; }
    sleep 0.5
  done; log "$1 ctx=$2 FAIL: timeout"; return 1; }
stop_server(){ echo "$1,$2,end,$(date '+%F %T')" >> "$RUN/windows.csv"; docker logs "$NAME" > "$RUN/server-$1-$2.log" 2>&1 || true
  grep -iE 'buffer size|offload|moe.?cache|mtp|draft|engram|per_layer|kv |fit|CUDA0|CPU_Mapped|CUDA_Host|pinned|hit|overrid' "$RUN/server-$1-$2.log" | head -120 > "$RUN/placement-$1-$2.txt" || true
  curl -s "localhost:$PORT/metrics" > "$RUN/metrics-$1-$2.txt" 2>/dev/null || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true; sleep 3; }

proof(){ # label ctx: where each part of the model lives, measured around ONE warm run
  local P="$RUN/placement-proof-$1-$2.txt" hpid io0 io1 d0 d1
  hpid=$(docker inspect -f '{{.State.Pid}}' "$NAME" 2>/dev/null || echo 0)
  { echo "== $1 ctx=$2 $(date -u +%T)"
    echo "-- VRAM of this process (nvidia-smi):"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -E "^$hpid," || echo "(pid $hpid not listed)"
    echo "-- resident RAM per GGUF file BEFORE:"; docker exec "$NAME" awk -f /lab/smaps.awk /proc/1/smaps || echo "(smaps unavailable)"
    echo "-- container RAM: $(docker stats --no-stream --format '{{.MemUsage}}' "$NAME" || true)"; } > "$P"
  io0=$(docker exec "$NAME" awk '/read_bytes/{print $2}' /proc/1/io 2>/dev/null || echo 0); d0=$(date +%s.%N)
  ( while true; do docker stats --no-stream --format '{{.CPUPerc}}' "$NAME" 2>/dev/null || true; sleep 1; done > "$RUN/placement-proof-cpu-$1-$2.txt" ) & local sp=$!
  cli_req speed --backend llama --ctx "$2" --run 9 --label "$1-proof" --out "$RUN/placement-proof.jsonl" $TXT_ARG >/dev/null || log "proof $1: answer failed"
  kill "$sp" 2>/dev/null || true
  io1=$(docker exec "$NAME" awk '/read_bytes/{print $2}' /proc/1/io 2>/dev/null || echo 0); d1=$(date +%s.%N)
  { echo "-- disk read by the process during the answer: $(( (io1-io0)/1048576 )) MB in $(awk "BEGIN{printf \"%.0f\",$d1-$d0}") s"
    echo "-- resident RAM per GGUF file AFTER:"; docker exec "$NAME" awk -f /lab/smaps.awk /proc/1/smaps || echo "(smaps unavailable)"
    echo "-- container CPU during the answer (samples): $(tr -d '%' < "$RUN/placement-proof-cpu-$1-$2.txt" | tr '\n' ' ' | cut -c1-300)"
    echo "-- UTC window $(date -u -d @"${d0%.*}" +%T)-$(date -u -d @"${d1%.*}" +%T) (see pcie.txt for rx MB/s in the window)"; } >> "$P"
  log "proof $1 ctx=$2 written"; }

# ---- models that fit in the GPU, on Ollama (same prompt, same sampling) ----
ollama_phase(){
  wait_gpu_free || { log "Ollama: GPU busy with another workload, skipping the smaller models"; return 0; }
  for OM in $OLLAMA_MODELS; do
    late && { log "DEADLINE: skipping $OM and the following ones"; break; }
    echo "$OM,all,start,$(date '+%F %T')" >> "$RUN/windows.csv"; log "== $OM (Ollama)"
    for CTX in $CONTEXTS; do for R in $(seq 1 "$RUNS"); do late && break
      cli_req speed --backend ollama --model "$OM" --ctx "$CTX" --run "$R" --label "$OM" --out "$RUN/speed.jsonl" $TXT_ARG || log "$OM $CTX run $R FAIL"; done
      curl -s localhost:11434/api/ps > "$RUN/ollama-ps-${OM//[:\/]/_}-$CTX.json"; done   # size vs size_vram: does it fit the GPU?
    curl -s localhost:11434/api/generate -d "{\"model\":\"$OM\",\"keep_alive\":0}" >/dev/null   # unload only what the lab loaded
    echo "$OM,all,end,$(date '+%F %T')" >> "$RUN/windows.csv"; log "$OM (loaded by the lab) unloaded"; sleep 3
  done; }

# ---- phase 1: Qwen4 speed + placement proof + small-case quality -------------
wait_gpu_free || exit 3
log "free VRAM: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$RUN/gpu-apps-before.csv" || echo "(NVML query failed)" > "$RUN/gpu-apps-before.csv"
echo "label,ctx,load_s" > "$RUN/load-times.csv"; echo "label,ctx,vram_used_mib" > "$RUN/vram-after-load.csv"
for S in $SCENARIOS; do
  late && { log "DEADLINE $DEADLINE reached: skipping $S and the rest of phase 1"; break; }
  if [ "$S" = OLLAMA ]; then ollama_phase; continue; fi
  wait_gpu_free || { log "$S: GPU busy with another workload, stopping"; break; }
  F=$(flags_for "$S"); [ "$F" = SKIP ] && { log "$S: SKIP (flag or model unavailable)"; continue; }
  for CTX in $CONTEXTS; do
    L="$S"; FF="$F"
    log "== Qwen4 $L ctx=$CTX: $FF"
    if ! start_server "$L" "$CTX" "$(model_for "$S")" "$FF"; then stop_server "$L" "$CTX"
      { [ -f "$RUN/ABORT" ] || [ -f "$RUN/YIELD" ]; } && break 2
      [ "$CTX" -ge 16384 ] || continue
      L="$S-kvq8"; FF="$F -ctk q8_0 -ctv q8_0"; log "$S ctx=$CTX did not start with KV f16: trying KV q8_0"
      start_server "$L" "$CTX" "$(model_for "$S")" "$FF" || { stop_server "$L" "$CTX"; continue; }
    fi
    echo "$L $CTX $(basename "$(model_for "$S")") $(common "$CTX") $FF" >> "$RUN/commands.txt"
    for R in $(seq 1 "$RUNS"); do late && break; cli_req speed --backend llama --ctx "$CTX" --run "$R" --label "$L" --out "$RUN/speed.jsonl" $TXT_ARG || log "$S $CTX run $R FAIL"; done
    [ "$CTX" = 8192 ] && proof "$L" "$CTX"
    [ "${SPEED_ONLY:-0}" != 1 ] && [ "$CTX" = 8192 ] && [[ "$S" =~ ^(B|C|D)$ ]] && { cli quality --backend llama --label "$S" --out "$RUN/quality.jsonl" || log "$S quality FAIL"; }
    stop_server "$L" "$CTX"; { [ -f "$RUN/ABORT" ] || [ -f "$RUN/YIELD" ]; } && { log "watchdog ABORT"; break 2; }
  done
done

# ---- phase 2: Qwen4 long context (planted bugs), IQ4 and Q3 ------------------
[ "${SPEED_ONLY:-0}" = 1 ] && QWEN3=""
for S in $( [ "${SPEED_ONLY:-0}" = 1 ] || echo B D ); do
  { [ -f "$RUN/ABORT" ] || [ -f "$RUN/YIELD" ]; } && break; late && { log "DEADLINE: skipping long context $S"; break; }
  F=$(flags_for "$S"); [ "$F" = SKIP ] && continue
  L="$S-long"; KV=""
  start_server "$L" "$LONG_CTX" "$(model_for "$S")" "$F" || { stop_server "$L" "$LONG_CTX"; KV="-ctk q8_0 -ctv q8_0"; L="$S-long-kvq8"
    log "$S: ctx $LONG_CTX did not start with KV f16; trying KV q8_0"; start_server "$L" "$LONG_CTX" "$(model_for "$S")" "$F $KV" || { stop_server "$L" "$LONG_CTX"; continue; }; }
  echo "$L $LONG_CTX $(basename "$(model_for "$S")") $(common "$LONG_CTX") $F $KV" >> "$RUN/commands.txt"
  for lc in lc16k lc32k; do cli longctx --backend llama --ctx "$LONG_CTX" --bundle "$RUN/$lc" --label "$L" --out "$RUN/longctx.jsonl" || log "$L $lc FAIL"; done
  proof "$L" "$LONG_CTX"
  stop_server "$L" "$LONG_CTX"
done

# ---- phase 3: Qwen3 on Ollama (same prompts, same sampling) ----
touch "$RUN/PHASE3"
if [ -n "$QWEN3" ] && [ ! -f "$RUN/ABORT" ] && [ ! -f "$RUN/YIELD" ] && ! late && wait_gpu_free; then
  log "== $QWEN3 via Ollama"; echo "QWEN3,all,start,$(date '+%F %T')" >> "$RUN/windows.csv"
  for CTX in $CONTEXTS; do for R in $(seq 1 "$RUNS"); do
    cli_req speed --backend ollama --model "$QWEN3" --ctx "$CTX" --run "$R" --label QWEN3 --out "$RUN/speed.jsonl" || log "QWEN3 $CTX run $R FAIL"; done
    curl -s localhost:11434/api/ps > "$RUN/qwen3-ps-$CTX.json"; done                  # size vs size_vram = Qwen3's own CPU offload
  cli quality --backend ollama --model "$QWEN3" --ctx 8192 --label QWEN3 --out "$RUN/quality.jsonl" || log "QWEN3 quality FAIL"
  for lc in lc16k lc32k; do cli longctx --backend ollama --model "$QWEN3" --ctx "$LONG_CTX" --bundle "$RUN/$lc" --label QWEN3 --out "$RUN/longctx.jsonl" || log "QWEN3 $lc FAIL"; done
  curl -s localhost:11434/api/ps > "$RUN/qwen3-ps-long.json"
  curl -s localhost:11434/api/generate -d "{\"model\":\"$QWEN3\",\"keep_alive\":0}" >/dev/null; log "Ollama: $QWEN3 (loaded by the lab itself) unloaded"; echo "QWEN3,all,end,$(date '+%F %T')" >> "$RUN/windows.csv"
fi
[ -f "$RUN/YIELD" ] && log "Lab yielded the GPU to another workload: $(cat "$RUN/YIELD")"
log "LAB END: $RUN"
}
exit $?
