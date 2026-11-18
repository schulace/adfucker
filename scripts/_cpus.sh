#!/usr/bin/env bash
# Optional CPU pinning for local jobs. By default nothing is pinned or capped (the OS scheduler
# shares the CPUs; a benchmark watchdog pins other jobs while a benchmark holds logs/gpu.lock).
# Set BM_CPUS (e.g. 8-10) to pin, BM_THREADS to cap thread / worker counts.
#   pinned CMD...   run a Linux command (on BM_CPUS if set; children inherit it)
#   winpin          prints the arguments that run a Windows venv python script through
#                   ml/winlimit.py (affinity + OMP/MKL caps) if BM_CPUS is set, else nothing
#   cap N           min(N, BM_THREADS) if BM_THREADS is set, else N (for --workers values)
BM_CPUS="${BM_CPUS:-}"
BM_THREADS="${BM_THREADS:-}"
pinned() { if [[ -n "$BM_CPUS" ]]; then taskset -c "$BM_CPUS" "$@"; else "$@"; fi; }
cap() { if [[ -n "$BM_THREADS" ]]; then echo $(( $1 < BM_THREADS ? $1 : BM_THREADS )); else echo "$1"; fi; }
winpin() { [[ -z "$BM_CPUS" ]] || echo "$(wslpath -w "$(dirname "${BASH_SOURCE[0]}")/../ml/winlimit.py")" --cpus "$BM_CPUS"; }
