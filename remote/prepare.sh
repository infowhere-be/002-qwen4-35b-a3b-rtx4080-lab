#!/usr/bin/env bash
# Builds llama.cpp in a container and downloads the GGUF into ~/qwen4-bench (isolated, idempotent).
# Usage: prepare.sh <llama_tag> <with_q3:0|1>
set -euo pipefail
{
TAG="$1"; WITH_Q3="${2:-0}"
B="$HOME/qwen4-bench"; mkdir -p "$B/models" "$B/hf-cache"
IMG="qwen4-llamacpp:$TAG"

need_gb(){ avail=$(df -BG --output=avail "$B" | tail -1 | tr -dc 0-9); [ "$avail" -ge "$1" ] || { echo "FAIL space: ${avail} GB free < $1 GB"; exit 1; }; echo "PASS space: ${avail} GB free (needs $1 GB)"; }

echo "== 1. llama.cpp image $TAG"
if docker image inspect "$IMG" >/dev/null 2>&1; then echo "PASS already exists: $IMG (commit $(docker run --rm --entrypoint cat "$IMG" /LLAMA_COMMIT))"
else
  docker build --build-arg LLAMA_TAG="$TAG" -t "$IMG" "$B/scripts" 2>&1 | tail -25
  echo "PASS built: $IMG (commit $(docker run --rm --entrypoint cat "$IMG" /LLAMA_COMMIT))"
fi
echo "== 1b. flags of this version"
docker run --rm --gpus all "$IMG" --help 2>&1 | grep -E -- '--moe-cache|-cmoe|--n-cpu-moe|--load-mode|-lm|--lazy|--spec-type|--spec-draft|--ple|--reasoning|-ctk|--cache-type|-fa|--flash-attn|--fit' | sed 's/^/  /' > "$B/flags-$TAG.txt" || true
cat "$B/flags-$TAG.txt"

dl(){ # $1 = folder in the repo, $2 = GB needed
  if ls "$B/models/$1"/*.gguf >/dev/null 2>&1 && [ "$(du -sBG "$B/models/$1" | tr -dc 0-9)" -ge "$(( $2 - 1 ))" ]; then echo "PASS already downloaded: $1"; return; fi
  need_gb $(( $2 + 10 ))
  while docker ps -q --filter "name=^qwen4-dl-$1$" | grep -q .; do echo "WARN previous download of $1 still running; waiting"; sleep 30; done
  docker run --rm --name "qwen4-dl-$1" -v "$B/models:/models" -v "$B/hf-cache:/root/.cache/huggingface" python:3.12-slim sh -c \
    "pip install -q 'huggingface_hub[hf_transfer]' && HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen4-35B-A3B-GGUF --include '$1/*' --local-dir /models"
  echo "PASS downloaded: $1"; ls -la "$B/models/$1"
}
echo "== 2. model UD-IQ4_XS (~32 GB)"; dl UD-IQ4_XS 32
if [ "$WITH_Q3" = "1" ]; then echo "== 3. model UD-Q3_K_XL (~31 GB)"; dl UD-Q3_K_XL 31; fi
sha=$(cd "$B/models" && find . -name '*.gguf' -printf '%s %p\n'); echo "$sha"
echo "PREPARATION END $(date -u +%FT%TZ)"
}
exit $?
