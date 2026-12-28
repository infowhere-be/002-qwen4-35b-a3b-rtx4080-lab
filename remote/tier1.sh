#!/usr/bin/env bash
# Tier 1 battery, server side: ONE night window of a resumable battery. Same rules as pilot.sh/bench.sh: one run at a time (flock on
# runs/.lock), its own container (qwen4-srv-tier1-<run id>, label qwen4.run=tier1-<run id>), never unloads what it did not load,
# fail-closed NVML gate, detached by the wrapper (`./qwen4-lab.sh tier1`). tier1.py does the work (state of all nights in
# ~/qwen4-bench/battery/<BATTERY_ID>/state.json); this script only guards and cleans up.
# Environment (all optional): RUN_ID, BATTERY_ID (default tier1), TIER1_STAGES ("T1B T1C T1E T1D T1A"), TIER1_MAX_MIN (270),
#   DEADLINE (HH:MM, LAB_TZ or server zone), MEM_CAP, TIER1_CONFIG (default <scripts>/tier1.json), CORPUS_DIR.
set -euo pipefail
{
B="$HOME/qwen4-bench"; S_DIR="$B/scripts"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"; RUN="$B/runs/tier1-$RUN_ID"; NAME="qwen4-srv-tier1-$RUN_ID"
BATTERY_ID="${BATTERY_ID:-tier1}"
mkdir -p "$B/runs" "$B/battery/$BATTERY_ID"
exec 9>"$B/runs/.lock"; flock -n 9 || { echo "FAIL: another lab run holds $B/runs/.lock (one run at a time)"; exit 4; }
mkdir -p "$RUN"; echo "$RUN" > "$B/runs/LAST"; echo "$$" > "$RUN/tier1.pid"; ps -o pgid= -p $$ | tr -d ' ' > "$RUN/lab.pgid"
. "$S_DIR/gpu_inventory.sh"
tz_date(){ if [ -n "${LAB_TZ:-}" ]; then TZ="$LAB_TZ" date "$@"; else date "$@"; fi; }
DEADLINE_EPOCH=""; [ -n "${DEADLINE:-}" ] && DEADLINE_EPOCH=$(tz_date -d "$(tz_date +%F) $DEADLINE" +%s)
[ -n "$DEADLINE_EPOCH" ] && [ "$DEADLINE_EPOCH" -lt "$(date +%s)" ] && DEADLINE_EPOCH=$(( DEADLINE_EPOCH + 86400 ))
log(){ echo "[$(tz_date +%H:%M:%S)] $*" | tee -a "$RUN/events.log"; }
IMG="qwen4-llamacpp:${LLAMA_TAG:-b13729}"
cleanup(){ docker rm -f "$NAME" >/dev/null 2>&1 || true; }   # only the container of this run
trap cleanup EXIT; trap "exit 130" INT HUP TERM

docker image inspect "$IMG" >/dev/null 2>&1 || { echo "FAIL image $IMG does not exist (run ./qwen4-lab.sh first)"; exit 1; }
CFG="${TIER1_CONFIG:-$S_DIR/tier1.json}"; [ -s "$CFG" ] || { echo "FAIL: $CFG not found"; exit 1; }
PORT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('port',18099))" "$CFG")
if ss -ltn | grep -q ":$PORT "; then echo "FAIL port $PORT is in use"; exit 1; fi
gpu_inventory >/dev/null || { echo "FAIL: NVML query failed (fail-closed)"; exit 3; }
ARGS=(--run-dir "$RUN" --run-id "tier1-$RUN_ID" --config "$CFG" --battery-dir "$B/battery/$BATTERY_ID" --battery-id "$BATTERY_ID"
      --max-min "${TIER1_MAX_MIN:-270}" --corpus-dir "${CORPUS_DIR:-$B/corpus}")
[ -n "$DEADLINE_EPOCH" ] && ARGS+=(--deadline-epoch "$DEADLINE_EPOCH")
[ -n "${TIER1_STAGES:-}" ] && ARGS+=(--stages "$TIER1_STAGES")
[ -n "${MEM_CAP:-}" ] && [ "$MEM_CAP" != auto ] && ARGS+=(--mem-cap "$MEM_CAP")
log "TIER1 START $RUN_ID battery=$BATTERY_ID stages=${TIER1_STAGES:-default} max=${TIER1_MAX_MIN:-270} min deadline=${DEADLINE:-none}"
python3 "$S_DIR/tier1.py" "${ARGS[@]}" 2>&1 | tee -a "$RUN/events.log"
rc=${PIPESTATUS[0]}
log "TIER1 END rc=$rc: $RUN"
exit "$rc"
}
exit $?
