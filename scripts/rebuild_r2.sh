#!/usr/bin/env bash
# Rebuilds the stage-2 classifier training pack r2 and the eval shards cls_val_fg / cls_test_fg
# (cls_cache under $ML_HOME), after the cache was lost. Same recipe as round 1 (scripts/cls_extract.sh)
# plus scripts/cls_round2_data.sh:
#   1. eval shards: extract cls_val_fg (40 clips) and cls_test_fg (800, test fonts) from their
#      existing frames under data/synth (frames kept)
#   2. per training set: re-synthesise the pruned clips with the original seed (GPU: the synth rule
#      masks), check clip.json / labels.jsonl against the originals, extract crops (frames pruned)
#        cls_train_fg_a 150 9101 fg   cls_train_fg_b 150 9102 fg   cls_train_proc 100 9202
#        cls_train_fg_c 1200 9103 fg  cls_train_fg_d 1200 9104 fg  cls_train_proc_b 300 9204
#   3. render 160 training views per variant (seed 778) -> refs_train_v160
#   4. pack r2 (six sets + refs_train_v160; consumed shards deleted, as originally)
#   5. render 160 strongly augmented views per variant (seed 779, cls_refs.py --strong)
#      -> refs_train_v160s (directory form, not in r2; training takes it separately)
# Resumable: every finished step is skipped, and each step resumes (synth skips DONE clips, extraction
# existing shards, views / pack are written atomically). Runs everything in the foreground; log
# logs/rebuild-r2.log (each step also logs to logs/cls-<step>.log). Start it on the dashboard:
#   claudash relay run --title "rebuild r2" --goal "..." -- scripts/rebuild_r2.sh
# The pruned original clip dirs are moved to data/synth/_r2_ref/<set> as the reference for the check
# and deleted once r2 is written. A mismatch stops the run (R2_ALLOW_DIFF=1: warn and go on).
# Smoke test: R2_SMOKE=N BM_ML_HOME=<scratch dir> scripts/rebuild_r2.sh: N clips per set and N views,
# synth into data/synth/_smoke_r2 (originals untouched, used as the reference), cache under BM_ML_HOME.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
export BM_NO_WINDOW=1
smoke=${R2_SMOKE:-0}
if [[ $smoke -gt 0 ]]; then
    [[ -n ${BM_ML_HOME:-} ]] && mkdir -p "$BM_ML_HOME"
    [[ -n ${BM_ML_HOME:-} && $(cd "$BM_ML_HOME" && pwd) != "$BM_ROOT/brandmask-ml" ]] \
        || { echo "R2_SMOKE needs BM_ML_HOME set to a scratch dir" >&2; exit 2; }
    export BM_ML_HOME
    LOG=$BM_ROOT/logs/rebuild-r2-smoke.log
    synth_root=_smoke_r2
else
    LOG=$BM_ROOT/logs/rebuild-r2.log
    synth_root=""
fi
mkdir -p "$BM_ROOT/logs"
cache=$ML_HOME/cls_cache
ref_root=data/synth/_r2_ref
TRAIN_SETS=(cls_train_fg_a:150:9101:fg cls_train_fg_b:150:9102:fg cls_train_proc:100:9202:
    cls_train_fg_c:1200:9103:fg cls_train_fg_d:1200:9104:fg cls_train_proc_b:300:9204:)
names="cls_train_fg_a cls_train_fg_b cls_train_proc cls_train_fg_c cls_train_fg_d cls_train_proc_b"
n_of() { if [[ $smoke -gt 0 && $smoke -lt $1 ]]; then echo "$smoke"; else echo "$1"; fi; }
shards() { ls "$cache/$1"/clip_*.npz 2>/dev/null | wc -l; }
step() { log "step: $*"; "$@" || { log "step failed: $*"; exit 1; }; }
log "rebuild r2 -> $cache$([[ $smoke -gt 0 ]] && echo " (smoke: $smoke clips per set)")"

# 0. the CLI (synth); built only if missing, so that other agents' Rust edits are not picked up
if [[ ! -x target/release/brandmask ]]; then
    step cargo build --release -p brandmask-cli
fi

# 1. eval shards (frames exist; --keep-frames: cls_val_fg is not a test set and would be pruned)
nv=$(n_of 40); nt=$(n_of 800)
if [[ $(shards cls_val_fg) -ge $nv && $(shards cls_test_fg) -ge $nt ]]; then
    log "eval shards: have cls_val_fg $nv, cls_test_fg $nt"
else
    step scripts/cls_extract.sh --workers 8 --keep-frames --only "cls_val_fg=data/synth/cls_val_fg:$nv" \
        --only "cls_test_fg=data/synth/cls_test_fg:$nt:test"
fi

# check_set SET REF DIR N: re-synthesised clips match the originals (labels.jsonl byte for byte;
# clip.json up to the clip count, the path separator, the newer "movie" field and float printing)
check_set() {
    "$PY" - "$@" <<'EOF'
import json, math, sys
from pathlib import Path
name, ref, new, n = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
def norm(j):
    j["background"] = j["background"].replace("\\", "/")
    j["config"].pop("clips", None)
    j.pop("movie", None)
    return j
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
bad, checked = [], 0
for i in range(n):
    r, c = ref / f"clip_{i:04d}", new / f"clip_{i:04d}"
    if not (r / "labels.jsonl").exists():
        continue
    checked += 1
    ok = (c / "labels.jsonl").read_bytes() == (r / "labels.jsonl").read_bytes()
    ok = ok and same(norm(json.loads((c / "clip.json").read_text())), norm(json.loads((r / "clip.json").read_text())))
    if not ok:
        bad.append(c.name)
print(f"check {name}: {checked - len(bad)}/{checked} clips match the originals" + (f"; differ: {' '.join(bad[:20])}" if bad else ""), flush=True)
sys.exit(1 if bad else 0)
EOF
}

# 2. training sets
if [[ -f $cache/packs/r2/meta.npz ]]; then
    log "training sets: pack r2 exists"
else
    for s in "${TRAIN_SETS[@]}"; do
        IFS=: read -r name clips seed bg <<<"$s"
        n=$(n_of "$clips")
        if [[ $(shards "$name") -ge $n ]]; then log "$name: have $n shards"; continue; fi
        rel=${synth_root:+$synth_root/}$name
        dir=data/synth/$rel
        if [[ $smoke -gt 0 ]]; then
            ref=data/synth/$name
        else
            ref=$ref_root/$name
            # the original (pruned) clips: DONE stops synth from regenerating them; keep them as the reference
            if [[ ! -d $ref && -n $(ls "$dir"/clip_*/PRUNED 2>/dev/null | head -n 1) ]]; then
                mkdir -p "$ref_root"
                log "$name: move the pruned original clips to $ref"
                mv "$dir" "$ref"
            fi
        fi
        mkdir -p "$dir"
        step with_gpu_lock scripts/cls_synth.sh --set "$rel:$n:$seed${bg:+:$bg}"
        if [[ -d $ref ]]; then
            check_set "$name" "$ref" "$dir" "$n" 2>&1 | tr -d '\r' | tee -a "$LOG" \
                || { [[ ${R2_ALLOW_DIFF:-0} == 1 ]] && log "$name: differs from the originals (R2_ALLOW_DIFF=1, going on)"; } \
                || { log "$name: re-synthesised clips differ from the originals; stopping (R2_ALLOW_DIFF=1 to go on)"; exit 1; }
        else
            log "$name: no reference clips to check against"
        fi
        step scripts/cls_extract.sh --workers 8 --only "$name=$dir:$n"
        [[ $(shards "$name") -ge $n ]] || { log "$name: only $(shards "$name")/$n shards"; exit 1; }
    done
fi

# 3. rendered training views (cls_views.sh skips an existing output)
step scripts/cls_views.sh --views "$(n_of 160)" --seed 778 --name refs_train_v160 --workers 8

# 4. pack r2 (cls_pack.py skips an existing pack)
step scripts/cls_distill.sh pack --name r2 --sets "$names" --refs refs_train_v160
"$PY" -c "
import json, numpy as np, sys
m = np.load(sys.argv[1])
src = m['src']
print(f'pack r2: {len(src)} crops ({int((src == 0).sum())} synth, {int((src == 1).sum())} rendered views); sets {json.loads(str(m[\"names\"]))[\"sets\"]}')
" "$(w "$cache/packs/r2/meta.npz")" 2>&1 | tr -d '\r' | tee -a "$LOG"
[[ $smoke -gt 0 ]] || log "expected (2026-11-17 build): 308187 crops (185787 synth, 122400 rendered views)"
if [[ $smoke -eq 0 && -d $ref_root ]]; then
    log "delete the reference clips $ref_root"
    rm -rf "$ref_root"
fi

# 5. strongly augmented views (separate input for training, not packed into r2; skipped if present)
step scripts/cls_views.sh --views "$(n_of 160)" --seed 779 --name refs_train_v160s --strong --workers 8
log "all done"
