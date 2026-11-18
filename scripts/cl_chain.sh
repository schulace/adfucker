#!/usr/bin/env bash
# Closed-loop stage-2 round, steps 1-5 chained (run after/alongside cl_data.sh train):
#   wait for cl-data -> cl_data.sh eval -> shard check -> pack r3s -> train cl_plain_emb4 on
#   r2 + r3s -> GT-crop eval and segment-crop eval (old r2t_plain_emb4 and new).
# Each step's own script holds the GPU lock while it needs the GPU. Stops at the first failure.
# Window brandmask:cl-chain, log logs/cl-chain.log.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=logs/cl-chain.log
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
wait_window() {
    while [[ -e "logs/$1.running" ]] && tmux list-windows -t brandmask -F '#W' | grep -qx "$1"; do sleep 30; done
}
# Run a script that relaunches itself into its own tmux window, then wait for that window.
step() {
    local win=$1; shift
    log "step: $* (window $win)"
    "$@" || { log "FAILED to launch: $*"; exit 1; }
    sleep 5
    wait_window "$win"
    if grep -qiE "Traceback|^Error|panicked|FAILED" "logs/$win.log" 2>/dev/null && ! grep -q "done" <(tail -n 3 "logs/$win.log"); then
        log "errors in logs/$win.log; stopping"; tail -n 20 "logs/$win.log" | tee -a "$LOG"; exit 1
    fi
}
free_c() { timeout 30 powershell.exe -NoProfile -Command "[math]::Floor((Get-PSDrive C).Free/1GB)" 2>/dev/null | tr -d '\r '; }

log "waiting for cl-data (train)"
wait_window cl-data
tail -n 3 logs/cl-data.log | tee -a "$LOG"
step cl-data scripts/cl_data.sh eval
WINPY="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")/brandmask-ml/venv/Scripts/python.exe"
log "shard check"
for s in cl_train_fg cl_train_foot cl_val_fg cl_test_fg cl_test_foot; do
    "$WINPY" "$(wslpath -w ml/seg_crops_check.py)" --shards "C:\\Users\\schulace\\brandmask-ml\\cls_cache\\$s" 2>&1 | tr -d '\r' | tail -n 6 | tee -a "$LOG"
done
f=$(free_c); log "C: ${f} GB free before packing"
if [[ ${f:-0} -lt 25 ]]; then log "less than 25 GB free on C:; not packing"; exit 1; fi
step cl-pack env BM_WIN_PREFIX=cl scripts/cls_distill.sh pack --name r3s --sets "cl_train_fg cl_train_foot"
step cl-student env BM_WIN_PREFIX=cl scripts/cls_distill.sh student --pack "r2 r3s" --teacher dino_r2 --run cl_plain_emb4:s_plain:1:4:teacher:30 --extra "--seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set cl_val_fg"
step cl-eval env BM_WIN_PREFIX=cl scripts/cls_distill.sh eval --results results3 cl_plain_emb4
step cl-segeval env BM_WIN_PREFIX=cl scripts/cls_distill.sh segeval --sets "test=cl_test_fg foot=cl_test_foot" --gt-results results2 r2t_plain_emb4
step cl-segeval env BM_WIN_PREFIX=cl scripts/cls_distill.sh segeval --sets "test=cl_test_fg foot=cl_test_foot" --gt-results results3 cl_plain_emb4
log "chain done (steps 1-5); next: export with the segment-fitted threshold, cl_e2e.sh new"
