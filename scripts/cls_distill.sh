#!/usr/bin/env bash
# Stage-2 classifier, distillation round: packing, teacher training, student distillation and
# evaluation (Windows venv; caches in %USERPROFILE%\brandmask-ml\cls_cache).
# Optional CPU pinning: BM_CPUS / BM_THREADS (scripts/_cpus.sh, ml/winlimit.py); none by default.
# Every GPU run holds the shared GPU lock (logs/gpu.lock, flock) for its whole duration, one lock
# per run, so that timing jobs of other agents can get in between runs.
#
#   scripts/cls_distill.sh pack --name NAME --sets "SET ..." [--refs "DIR ..."] [--base PACK] [--keep-sources]
#       ml/cls_pack.py -> cls_cache/packs/NAME (CPU only).                  window cls-pack
#   scripts/cls_distill.sh teacher --pack NAME --ckpt NAME [--epochs 30]
#       ml/train_classifier.py dino, input 112, alpha 0.5.                 window cls-teacher
#   scripts/cls_distill.sh student --pack "NAME [NAME ...]" --teacher CKPT --run NAME:ARCH:KD:EMB:PROTOS:EPOCHS
#       [--run ...] [--extra "ARGS"]  ml/train_student.py (packs concatenated), runs one after another.
#                                                                           window cls-student
#   scripts/cls_distill.sh eval --groups "G=SET,SET ..." [--refs refs_v20.npz] [--results results2] CKPT...
#       ml/eval_classifier.py (CKPT = checkpoint name in cls_cache/ckpt).   window cls-eval
#   scripts/cls_distill.sh export --ckpt CKPT [--teacher CKPT] [--results results2]
#       [--reject-threshold T --reject-note TEXT]
#       ml/cls_export_burn.py -> cls_cache/export/CKPT (ONNX, safetensors, reference data; CPU only,
#       uses <results>/CKPT.json for the reject threshold if present, unless --reject-threshold).
#                                                                           window cls-export
#   scripts/cls_distill.sh segeval --sets "G=SET,SET ..." [--shards DIR] [--fit-set cl_val_fg]
#       [--results segresults] [--gt-results results2] [--thresholds 0.1,0.3] CKPT...
#       ml/eval_segments.py on stage-1 segment crops (brandmask seg-crops shards in cls_cache).
#                                                                           window cls-segeval
# Logs: logs/cls-<command>.log. BM_WIN_PREFIX (default cls) renames the window and log prefix.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_cpus.sh
cmd="${1:-}"
case "$cmd" in
    pack|teacher|student|eval|export|segeval) ;;
    *) echo "usage: $0 pack|teacher|student|eval|export|segeval ..." >&2; exit 2 ;;
esac
in_tmux_window "${BM_WIN_PREFIX:-cls}-$cmd" "$@"
shift

WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
cache="$WIN_HOME/brandmask-ml/cls_cache"
lock=/home/schulace/prog/adfucker/logs/gpu.lock
w() { wslpath -w "$1"; }
run_py() { pinned "$py" $(winpin) "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -v "xFormers" | tee -a "$LOG"; }
# gpu_py ARGS...: run_py under the exclusive GPU lock (held until the python process exits)
gpu_py() {
    log "waiting for the GPU lock"
    # shellcheck disable=SC2046
    flock "$lock" ${BM_CPUS:+taskset -c $BM_CPUS} "$py" $(winpin) "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -v "xFormers" | tee -a "$LOG"
    log "GPU lock released"
}
common=(--cache "$(w "$cache")" --library "$(w data/library_bench)" --spend "$(w ml/brand_spend.tsv)")

case "$cmd" in
pack)
    # Disk: the pack is the one copy of the crops. By default the consumed per-set shards and the
    # --base pack (which the new pack contains) are deleted once the pack is written;
    # --keep-sources keeps them.
    # --shards DIR: read the --sets shards from DIR instead of the cache (e.g. segment crops on the
    # WSL disk); --keep-base: delete the consumed shards but keep the --base pack.
    name=""; sets=""; refs=""; base=""; keep=0; keep_base=0; shards="$cache"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name) name="$2"; shift 2 ;;
            --sets) sets="$2"; shift 2 ;;
            --refs) refs="$2"; shift 2 ;;
            --base) base="$2"; shift 2 ;;
            --shards) shards="$2"; shift 2 ;;
            --keep-sources) keep=1; shift ;;
            --keep-base) keep_base=1; shift ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    rargs=()
    for r in $refs; do rargs+=("$(w "$cache/$r")"); done
    sargs=()
    for s in $sets; do sargs+=("$s"); done
    xargs_=()
    [[ -n "$base" ]] && xargs_+=(--base "$(w "$cache/packs/$base")")
    if [[ $keep -eq 0 ]]; then
        xargs_+=(--delete-sources)
        [[ -n "$base" && $keep_base -eq 0 ]] && xargs_+=(--delete-base)
    fi
    log "pack $name: sets $sets; refs $refs${base:+; base $base}$([[ $keep -eq 0 ]] && echo '; deleting consumed shards/base afterwards')"
    run_py "$(w ml/cls_pack.py)" --cache "$(w "$shards")" --out "$(w "$cache/packs/$name")" --sets "${sargs[@]}" \
        ${rargs[@]+--refs "${rargs[@]}"} ${xargs_[@]+"${xargs_[@]}"}
    [[ -f "$cache/packs/$name/meta.npz" ]] || { log "packing failed"; exit 1; }
    ;;
teacher)
    pack=""; ck=""; epochs=30
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --pack) pack="$2"; shift 2 ;;
            --ckpt) ck="$2"; shift 2 ;;
            --epochs) epochs="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    out="$cache/ckpt/$ck.pt"
    if [[ -f "$out" ]]; then log "have $out"; exit 0; fi
    log "train teacher dino input 112 alpha 0.5 on pack $pack ($epochs epochs) -> $out"
    gpu_py "$(w ml/train_classifier.py)" "${common[@]}" --arch dino --input 112 --alpha 0.5 --epochs "$epochs" \
        --batch 512 --pack "$(w "$cache/packs/$pack")" --out "$(w "$out")"
    [[ -f "$out" ]] || { log "teacher training failed"; exit 1; }
    ;;
student)
    pack=""; teacher=""; runs=(); extra=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --pack) pack="$2"; shift 2 ;;
            --teacher) teacher="$2"; shift 2 ;;
            --run) runs+=("$2"); shift 2 ;;
            --extra) extra="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    for r in "${runs[@]}"; do
        IFS=: read -r name arch kd emb protos epochs <<<"$r"
        out="$cache/ckpt/$name.pt"
        if [[ -f "$out" ]]; then log "have $out"; continue; fi
        targs=()
        [[ -n "$teacher" ]] && targs=(--teacher "$(w "$cache/ckpt/$teacher.pt")")
        log "student $name: $arch kd $kd emb $emb protos $protos epochs $epochs $extra"
        pargs=()
        # a pack is a name in cls_cache/packs or an absolute WSL path (e.g. a pack on the WSL disk)
        for p in $pack; do if [[ "$p" == /* ]]; then pargs+=("$(w "$p")"); else pargs+=("$(w "$cache/packs/$p")"); fi; done
        # shellcheck disable=SC2086
        gpu_py "$(w ml/train_student.py)" "${common[@]}" --pack "${pargs[@]}" "${targs[@]}" \
            --arch "$arch" --kd "$kd" --emb "$emb" --init-protos "$protos" --epochs "$epochs" --out "$(w "$out")" $extra
        [[ -f "$out" ]] || { log "student $name failed"; exit 1; }
    done
    ;;
eval)
    groups="new=cls_test_fg old=eval2_fg,eval2_proc,eval_curved_fg"; refs=refs_v20.npz; results=results2; cks=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --groups) groups="$2"; shift 2 ;;
            --refs) refs="$2"; shift 2 ;;
            --results) results="$2"; shift 2 ;;
            *) cks+=("$(w "$cache/ckpt/$1.pt")"); shift ;;
        esac
    done
    log "evaluate ${#cks[@]} checkpoints on $groups"
    gpu_py "$(w ml/eval_classifier.py)" "${common[@]}" --refs "$(w "$cache/$refs")" --out-dir "$(w "$cache/$results")" \
        --groups "$groups" "${cks[@]}"
    ;;
export)
    ck=""; teacher=""; results=results2; eargs=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --ckpt) ck="$2"; shift 2 ;;
            --teacher) teacher="$2"; shift 2 ;;
            --results) results="$2"; shift 2 ;;
            --reject-threshold) eargs+=(--reject-threshold "$2"); shift 2 ;;
            --reject-note) eargs+=(--reject-note "$2"); shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    [[ -f "$cache/$results/$ck.json" ]] && eargs+=(--result "$(w "$cache/$results/$ck.json")")
    [[ -n "$teacher" ]] && eargs+=(--teacher "$(w "$cache/ckpt/$teacher.pt")")
    log "export $ck -> $cache/export/$ck"
    run_py "$(w ml/cls_export_burn.py)" "${common[@]}" --ckpt "$(w "$cache/ckpt/$ck.pt")" --out "$(w "$cache/export/$ck")" \
        "${eargs[@]}"
    [[ -f "$cache/export/$ck/student.onnx" ]] || { log "export failed"; exit 1; }
    ;;
segeval)
    # --shards DIR: the segment shard sets live in DIR (default: the cache)
    sets=""; fit=cl_val_fg; results=segresults; gtres=results2; cks=(); shards="$cache"; thr=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --sets) sets="$2"; shift 2 ;;
            --shards) shards="$2"; shift 2 ;;
            --fit-set) fit="$2"; shift 2 ;;
            --results) results="$2"; shift 2 ;;
            --gt-results) gtres="$2"; shift 2 ;;
            --thresholds) thr="$2"; shift 2 ;;
            *) cks+=("$(w "$cache/ckpt/$1.pt")"); shift ;;
        esac
    done
    log "segment-crop evaluation of ${#cks[@]} checkpoints on $sets (threshold fit on $fit)"
    gpu_py "$(w ml/eval_segments.py)" "${common[@]}" --cache "$(w "$shards")" --out-dir "$(w "$cache/$results")" --sets "$sets" --fit-set "$fit" \
        --gt-results "$(w "$cache/$gtres")" ${thr:+--thresholds "$thr"} "${cks[@]}"
    ;;
esac
log "done"
