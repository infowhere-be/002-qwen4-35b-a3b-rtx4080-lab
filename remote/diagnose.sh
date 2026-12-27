#!/usr/bin/env bash
# READ-ONLY hardware/runtime diagnosis of the GPU server for the Qwen4 benchmark. Changes nothing.
set -uo pipefail
sec(){ printf '\n== %s ==\n' "$*"; }
sec "Host / OS"; uname -a; grep PRETTY_NAME /etc/os-release
sec "CPU"; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|MHz|L3|Flags' | sed 's/Flags:.*avx512.*/Flags: (has avx512)/; s/Flags:.*avx2.*/Flags: (has avx2, no avx512)/'
sec "Load"; uptime
sec "RAM / swap"; free -h; grep -E 'MemAvailable|SwapTotal|SwapFree|HugePages_Total' /proc/meminfo
sec "RAM type (needs sudo -n, else unknown)"; sudo -n dmidecode -t memory 2>/dev/null | grep -E '^\s+(Type|Speed|Configured Memory Speed|Size):' | sort | uniq -c || echo "unknown (no passwordless sudo)"
sec "Top RAM users"; ps -eo rss,comm --sort=-rss | head -12 | awk '{printf "%8.1f GB  %s\n",$1/1048576,$2}'
sec "GPU"; nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,compute_cap --format=csv
sec "CUDA version reported by driver"; nvidia-smi | grep -o 'CUDA Version: [0-9.]*'
sec "GPU processes (VRAM per process)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  printf 'pid %s -> container: ' "$p"; c=$(cat /proc/$p/cgroup 2>/dev/null | grep -o 'docker-[0-9a-f]\{12\}' | head -1 | cut -c8-); [ -n "$c" ] && docker ps --filter id="$c" --format '{{.Names}}' || echo "(host)"
done
sec "NVMe / disks"; lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN; df -h "$HOME" /tmp
sec "NVMe PCIe link"; for d in /sys/class/nvme/nvme*; do echo "$(basename $d): $(cat $d/model 2>/dev/null) link $(cat $d/device/current_link_speed 2>/dev/null) x$(cat $d/device/current_link_width 2>/dev/null)"; done
sec "Runtimes"; docker --version; (nvcc --version 2>/dev/null | tail -1) || echo "nvcc: not on host (build runs in a CUDA container)"
docker info 2>/dev/null | grep -iE 'runtimes|default runtime|cgroup'
python3 --version 2>/dev/null || echo "python3: missing"
sec "Ollama"; curl -s localhost:11434/api/version; echo; curl -s localhost:11434/api/ps | python3 -c 'import sys,json; [print(m["name"], round(m.get("size_vram",0)/2**30,1),"GB VRAM") for m in json.load(sys.stdin).get("models",[])]' 2>/dev/null
sec "Existing Qwen4 files (reuse)"; find "$HOME" -maxdepth 5 -iname '*qwen4*gguf' -printf '%s %p\n' 2>/dev/null | awk '{printf "%.1f GB %s\n",$1/1e9,$2}' || true
echo; echo "DIAGNOSIS END $(date -u +%FT%TZ)"
