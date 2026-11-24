#!/usr/bin/env bash
# Holds the GPU lease (with_gpu_lock: claudash gpu0, or the directory lock) until job window JOB ends.
# For a job started under the directory lock before the claudash lease existed, so the dashboard
# shows the GPU busy and queues other GPU work behind it.
# Usage: scripts/hold_gpu.sh JOB   -> window brandmask:hold-JOB, log logs/hold-JOB.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window "hold-$1" "$@"
job=$1
log "holding the GPU lease until job $job ends"
with_gpu_lock wait_job "$job"
log "job $job ended; lease released"
log "done"
