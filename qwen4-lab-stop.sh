#!/usr/bin/env bash
# Stops the Qwen4 lab on the GPU server: kills only bench.sh, the qwen4-srv container and qwen4-dl-* downloads (all ours).
# Why you run it: it changes state on the server. It does not touch Ollama or any other container.
# Usage: QWEN4_HOST=user@your-gpu-server ./qwen4-lab-stop.sh     (CONFIRM=y skips the prompt)
set -euo pipefail
{
source "$(dirname "$0")/lib.sh"
head1 "Stop the Qwen4 lab — $(now_local)"
ssh "$HOST" 'pgrep -af "qwen4-bench/scripts/bench.sh" || echo "(no bench.sh running)"; docker ps --filter name=qwen4- --format "{{.Names}} {{.Status}}"'
{ [ "${CONFIRM:-}" = y ] && r=y || read -r -p "Stop what is listed above? [y/N] " r; }; [ "$r" = "y" ] || { warn "cancelled"; exit 0; }
ssh "$HOST" 'pkill -f "qwen4-bench/scripts/bench.sh" || true; sleep 1; for c in $(docker ps -q --filter name=qwen4-); do docker rm -f "$c" >/dev/null; done; docker ps --filter name=qwen4- --format "{{.Names}}" | grep -q . && echo FAIL || echo PASS-stopped'
ok "lab stopped (partial results stay in ~/qwen4-bench/runs on the server)"
}
exit $?
