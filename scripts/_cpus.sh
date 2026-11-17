#!/usr/bin/env bash
# Local CPU budget for heavy jobs (synth, view rendering, extraction, packing, training): each agent
# gets a fixed set of logical CPUs instead of a shared CPU lock. Override with BM_CPUS / BM_THREADS.
#   pinned CMD...   run a Linux command on the CPU set (children inherit it)
#   winpin SCRIPT   prints the arguments that run a Windows venv python script through ml/winlimit.py
#                   (Windows affinity + OMP/MKL thread caps; taskset has no effect on .exe processes)
#   cap N           min(N, BM_THREADS), for --workers values
BM_CPUS="${BM_CPUS:-8-10}"
BM_THREADS="${BM_THREADS:-3}"
pinned() { taskset -c "$BM_CPUS" "$@"; }
cap() { echo $(( $1 < BM_THREADS ? $1 : BM_THREADS )); }
winpin() { echo "$(wslpath -w "$(dirname "${BASH_SOURCE[0]}")/../ml/winlimit.py")" --cpus "$BM_CPUS"; }
