# Shared settings and colours for the Qwen4-35B-A3B benchmark wrappers (sourced, not run).
# QWEN4_HOST is required: the SSH target of the GPU server, e.g. user@your-gpu-server.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  C_G=$'\e[32m'; C_R=$'\e[31m'; C_Y=$'\e[33m'; C_B=$'\e[1m'; C_0=$'\e[0m'
else
  C_G=""; C_R=""; C_Y=""; C_B=""; C_0=""
fi
ok()   { printf '%sPASS%s %s\n' "$C_G" "$C_0" "$*"; }
fail() { printf '%sFAIL%s %s\n' "$C_R" "$C_0" "$*"; }
warn() { printf '%sWARN%s %s\n' "$C_Y" "$C_0" "$*"; }
head1(){ printf '\n%s== %s ==%s\n' "$C_B" "$*" "$C_0"; }

if [ -z "${QWEN4_HOST:-}" ]; then
  fail "QWEN4_HOST is not set: set QWEN4_HOST=user@your-gpu-server"
  exit 1
fi
HOST="$QWEN4_HOST"
REMOTE_DIR="qwen4-bench"                       # under the server user's $HOME, isolated
LOCAL_LOGS="$HOME/qwen4-bench-logs"
LLAMA_TAG="${LLAMA_TAG:-b13729}"               # llama.cpp release with Qwen4 (#33626) and the --moe-cache-fit fix (b13725)
mkdir -p "$LOCAL_LOGS"

# Time zone for printed times and START_AT: LAB_TZ (e.g. Europe/Paris), default = this machine's local zone.
tz_date() { if [ -n "${LAB_TZ:-}" ]; then TZ="$LAB_TZ" date "$@"; else date "$@"; fi; }
now_local() { tz_date '+%d/%m %H:%M:%S'; }
# epoch -> "dd/mm HH:MM" (BSD/macOS or GNU date)
epoch_fmt() { tz_date -r "$1" '+%d/%m %H:%M' 2>/dev/null || tz_date -d "@$1" '+%d/%m %H:%M'; }
# today's HH:MM -> epoch (BSD/macOS or GNU date)
hhmm_epoch() { local d; d=$(tz_date +%F)
  tz_date -j -f "%Y-%m-%d %H:%M" "$d $1" +%s 2>/dev/null || tz_date -d "$d $1" +%s; }

push_remote() {
  ssh "$HOST" "mkdir -p ~/$REMOTE_DIR/scripts"
  scp -q -r "$HERE/remote/." "$HOST:$REMOTE_DIR/scripts/"
}
