#!/usr/bin/env bash
# Pilot of the offload-vs-resident benchmark, server side. Same rules as bench.sh: one run at a time (flock on runs/.lock), its own
# container (qwen4-srv-<run id>, label qwen4.run=<run id>), never unloads what it did not load, fail-closed NVML gate, detached by
# the wrapper (`./qwen4-lab.sh pilot`). The Python harness (pilot.py) does the work; this script only guards and cleans up.
# Usage: pilot.sh                      (everything via environment, all optional)
#   RUN_ID, PILOT_STAGES ("P0 P1 P4 P3 P5 P2"), PILOT_MAX_MIN (120), DEADLINE (HH:MM, LAB_TZ or server zone), MEM_CAP (e.g. 22g),
#   PILOT_CONFIG (default <scripts>/pilot.json), CORPUS_DIR (default ~/qwen4-bench/corpus), PILOT_STATE (state.json of an earlier run).
set -euo pipefail
{
B="$HOME/qwen4-bench"; S_DIR="$B/scripts"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"; RUN="$B/runs/pilot-$RUN_ID"; NAME="qwen4-srv-pilot-$RUN_ID"
mkdir -p "$B/runs"
exec 9>"$B/runs/.lock"; flock -n 9 || { echo "FAIL: another lab run holds $B/runs/.lock (one run at a time)"; exit 4; }
mkdir -p "$RUN"; echo "$RUN" > "$B/runs/LAST"; echo "$$" > "$RUN/pilot.pid"; ps -o pgid= -p $$ | tr -d ' ' > "$RUN/lab.pgid"
. "$S_DIR/gpu_inventory.sh"
tz_date(){ if [ -n "${LAB_TZ:-}" ]; then TZ="$LAB_TZ" date "$@"; else date "$@"; fi; }
DEADLINE_EPOCH=""; [ -n "${DEADLINE:-}" ] && DEADLINE_EPOCH=$(tz_date -d "$(tz_date +%F) $DEADLINE" +%s)
[ -n "$DEADLINE_EPOCH" ] && [ "$DEADLINE_EPOCH" -lt "$(date +%s)" ] && DEADLINE_EPOCH=$(( DEADLINE_EPOCH + 86400 ))
log(){ echo "[$(tz_date +%H:%M:%S)] $*" | tee -a "$RUN/events.log"; }
IMG="qwen4-llamacpp:${LLAMA_TAG:-b13729}"
cleanup(){ docker rm -f "$NAME" >/dev/null 2>&1 || true; }   # only the container of this run
trap cleanup EXIT; trap "exit 130" INT HUP TERM

docker image inspect "$IMG" >/dev/null 2>&1 || { echo "FAIL image $IMG does not exist (run ./qwen4-lab.sh first)"; exit 1; }
CFG="${PILOT_CONFIG:-$S_DIR/pilot.json}"; [ -s "$CFG" ] || { echo "FAIL: $CFG not found"; exit 1; }
PORT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('port',18099))" "$CFG")
if ss -ltn | grep -q ":$PORT "; then echo "FAIL port $PORT is in use"; exit 1; fi
gpu_inventory >/dev/null || { echo "FAIL: NVML query failed (fail-closed)"; exit 3; }
ARGS=(--run-dir "$RUN" --run-id "pilot-$RUN_ID" --config "$CFG" --max-min "${PILOT_MAX_MIN:-120}" --corpus-dir "${CORPUS_DIR:-$B/corpus}")
[ -n "$DEADLINE_EPOCH" ] && ARGS+=(--deadline-epoch "$DEADLINE_EPOCH")
[ -n "${PILOT_STAGES:-}" ] && ARGS+=(--stages "$PILOT_STAGES")
[ -n "${MEM_CAP:-}" ] && [ "$MEM_CAP" != auto ] && ARGS+=(--mem-cap "$MEM_CAP")
log "PILOT START $RUN_ID stages=${PILOT_STAGES:-default} max=${PILOT_MAX_MIN:-120} min deadline=${DEADLINE:-none}"
python3 "$S_DIR/pilot.py" "${ARGS[@]}" 2>&1 | tee -a "$RUN/events.log"
rc=${PIPESTATUS[0]}
log "PILOT END rc=$rc: $RUN"
exit "$rc"
}
exit $?
