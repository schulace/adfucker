"""Runs a Python script (uv environment) restricted to a CPU set and a thread budget.

taskset from WSL has no effect on Windows processes, so local jobs on the Windows side go through
this wrapper: it pins its own process to the given logical CPUs (Windows child processes, and so
multiprocessing workers, inherit the affinity), sets the BLAS/OpenMP thread variables to the number
of CPUs (torch's intra-op pool follows OMP_NUM_THREADS) and runs the script as a child process,
passing the exit code through.

Only used when a launcher sets BM_CPUS (scripts/_cpus.sh); by default jobs are not pinned.
Usage: python winlimit.py --cpus 8-10 SCRIPT [ARGS...]
"""
import ctypes
import os
import subprocess
import sys


def parse_cpus(spec):
    cpus = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return sorted(cpus)


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "--cpus":
        raise SystemExit(__doc__)
    cpus = parse_cpus(sys.argv[2])
    mask = sum(1 << c for c in cpus)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
        raise SystemExit(f"SetProcessAffinityMask({mask:#x}) failed: error {ctypes.get_last_error()}")
    n = str(len(cpus))
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BM_CPU_THREADS"):
        env[k] = n
    print(f"[winlimit] CPUs {sys.argv[2]} (mask {mask:#x}), {n} threads", flush=True)
    sys.exit(subprocess.call([sys.executable, *sys.argv[3:]], env=env))


if __name__ == "__main__":
    main()
