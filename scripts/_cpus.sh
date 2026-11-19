#!/usr/bin/env bash
# Optional CPU pinning for local jobs. By default nothing is pinned or capped.
# Set BM_CPUS (e.g. 8-10) to pin, BM_THREADS to cap thread / worker counts.
#   pinned CMD...   run a command; on Windows only venv python scripts can be pinned (winpin),
#                   so this runs CMD unpinned (with a note when BM_CPUS is set)
#   winpin          prints the arguments that run a venv python script through ml/winlimit.py
#                   (affinity + OMP/MKL caps) if BM_CPUS is set, else nothing
#   cap N           min(N, BM_THREADS) if BM_THREADS is set, else N (for --workers values)
BM_CPUS="${BM_CPUS:-}"
BM_THREADS="${BM_THREADS:-}"
pinned() {
    [[ -z "$BM_CPUS" || "$1" == *python* ]] || echo "note: BM_CPUS=$BM_CPUS not applied to $(basename "$1") (no taskset on Windows)" >&2
    "$@"
}
cap() { if [[ -n "$BM_THREADS" ]]; then echo $(( $1 < BM_THREADS ? $1 : BM_THREADS )); else echo "$1"; fi; }
winpin() { [[ -z "$BM_CPUS" ]] || echo "$(cygpath -w "$(dirname "${BASH_SOURCE[0]}")/../ml/winlimit.py")" --cpus "$BM_CPUS"; }
