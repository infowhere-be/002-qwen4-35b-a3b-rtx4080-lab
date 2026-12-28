# GPU process inventory through NVML (nvidia-smi), sourced by bench.sh. FAIL-CLOSED: if the query fails or returns
# something that is not a process table, the GPU is reported busy. Tested in tests/test_gpu_inventory.py.

gpu_inventory() {   # prints "pid, process_name, used_mib" per compute process; returns 1 when the query itself fails
  local o
  o=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null) || return 1
  o=$(printf '%s\n' "$o" | sed '/^[[:space:]]*$/d')
  if [ -n "$o" ] && printf '%s\n' "$o" | grep -qvE '^[0-9]+,'; then return 1; fi   # error text instead of a table
  [ -z "$o" ] || printf '%s\n' "$o"
}

gpu_foreign() {     # $1 = host pids that belong to this run (space separated, may be empty)
  # prints what makes the GPU busy; returns 0 = BUSY (a foreign process holds VRAM, or the query failed), 1 = free
  local own="${1:-}" inv line pid found=1
  if ! inv=$(gpu_inventory); then echo "NVML query failed (fail-closed: the GPU is treated as busy)"; return 0; fi
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    pid=${line%%,*}; pid=${pid// /}
    case " $own " in *" $pid "*) continue ;; esac
    echo "$line"; found=0
  done <<<"$inv"
  return $found
}
