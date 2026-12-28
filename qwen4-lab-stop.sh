#!/usr/bin/env bash
# Stops ONE lab run on the GPU server: the run named in ~/qwen4-bench/runs/LAST, and nothing else. That run's process group
# (recorded in <run>/lab.pgid, checked against its run id so a recycled pid is never touched) and the containers carrying
# the Docker label qwen4.run=<run id>. It never matches by name prefix or by `pkill -f`, and it does not touch Ollama,
# another run, or any other container.
# Why you run it: it changes state on the server.
# Usage: QWEN4_HOST=user@your-gpu-server ./qwen4-lab-stop.sh     (CONFIRM=y skips the prompt)
set -euo pipefail
{
source "$(dirname "$0")/lib.sh"
head1 "Stop the Qwen4 lab — $(now_local)"
# The same script shows what it will do (mode=show) and then does it (mode=stop); every value is a positional argument.
REMOTE_SCRIPT='mode="$1"; D="$HOME/$2"; RUN=$(cat "$D/runs/LAST" 2>/dev/null) || { echo "(no run recorded in LAST)"; exit 0; }
ID=$(basename "$RUN"); PGID=$(cat "$RUN/lab.pgid" 2>/dev/null || true)
running() { pgrep -g "$PGID" >/dev/null 2>&1 && ps -o stat= -p "$(pgrep -d, -g "$PGID")" | grep -qv "^Z"; }
alive=0; if [ -n "$PGID" ] && ps -o args= -p "$PGID" 2>/dev/null | grep -qF -- "$ID"; then alive=1; fi
echo "run: $ID"
if [ "$alive" = 1 ]; then echo "process group $PGID:"; ps -o pid=,etime=,args= -p "$(pgrep -d, -g "$PGID")" | cut -c1-160; else echo "process group: (not running)"; fi
echo "containers (label qwen4.run=$ID):"; docker ps -a --filter "label=qwen4.run=$ID" --format "  {{.Names}} {{.Status}}"
[ "$mode" = stop ] || exit 0
if [ "$alive" = 1 ]; then kill -TERM -- "-$PGID" 2>/dev/null || true; for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 1; running || break; done; kill -KILL -- "-$PGID" 2>/dev/null || true; fi
for c in $(docker ps -aq --filter "label=qwen4.run=$ID"); do docker rm -f "$c" >/dev/null; done
if [ -n "$(docker ps -aq --filter "label=qwen4.run=$ID")" ] || { [ "$alive" = 1 ] && running; }; then echo FAIL; exit 1; fi
echo PASS-stopped'
ssh "$HOST" "$(printf '%q ' bash -c "$REMOTE_SCRIPT" _ show "$REMOTE_DIR")"
{ [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Stop what is listed above? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }
ssh "$HOST" "$(printf '%q ' bash -c "$REMOTE_SCRIPT" _ stop "$REMOTE_DIR")"
ok "lab run stopped (partial results stay in ~/qwen4-bench/runs on the server)"
}
exit $?
