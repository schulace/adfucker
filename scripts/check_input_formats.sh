#!/usr/bin/env bash
# End-to-end check of the generic frame input. Each synth clip (CLIP/frames/*.png) is
# converted with ffmpeg and run through `brandmask run` as:
#
#   png         the PNG frame dir (reference)
#   rgb24_raw   headerless rgb24 file, --raw WxH:rgb24:FPS        (must equal png byte for byte)
#   y4m         .y4m file (4:2:0, BT.709 limited) -> I420
#   y4m_stdin   the same .y4m piped on stdin                     (must equal y4m)
#   nv12_stdin  the same YUV samples repacked as nv12, piped on stdin with --raw  (must equal y4m)
#   mkv_i420    the same YUV samples in a rawvideo .mkv (ffmpeg source, yuv420p passed through)
#   mkv_rgb     that .mkv with --ffmpeg-rgb (ffmpeg converts to RGB on the CPU; reference for
#               what 4:2:0 costs independently of the GPU converter)
#
# and every run is compared with png (and the YUV ones with y4m): masks byte-identical,
# binary mask IoU, detection records, per-frame (brand, variant, action) sets; plus
# `brandmask eval` against the clip's ground truth.
#
# Usage: scripts/check_input_formats.sh [--name N] [--out DIR] [--fps F] [--resume] CLIP... [-- run args...]
#   --name    job / tmux window name (default input-check)
#   --out     output root (default data/runs/<name>; one dir per clip)
#   --resume  keep earlier results: reuse converted inputs and skip runs that finished
#             (DONE marker and exit status 0 in the log); others are redone from scratch
#   run args  passed to every run, e.g. --library data/library_bench --proposal M.json
#             --scores C.json --masks-only
# Env: BIN brandmask binary (default target/release/brandmask, rebuilt first).
# Runs in tmux window <name> (BM_NO_TMUX=1: foreground). Log: logs/<name>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
all=("$@")
name=""; out=""; fps=30; resume=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) name="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --fps) fps="$2"; shift 2 ;;
        --resume) resume=1; shift ;;
        *) break ;;
    esac
done
clips=()
while [[ $# -gt 0 && "$1" != "--" ]]; do clips+=("$1"); shift; done
[[ $# -gt 0 ]] && shift
run_args=("$@")
[[ ${#clips[@]} -gt 0 ]] || { echo "usage: scripts/check_input_formats.sh [--name N] [--out DIR] [--fps F] CLIP... [-- run args...]" >&2; exit 2; }
name="${name:-input-check}"
source scripts/_tmux.sh
in_tmux_window "$name" "${all[@]}"

out="${out:-data/runs/$name}"
bin="${BIN:-target/release/brandmask}"
[[ -n "$out" && "$out" != "/" ]] || { log "bad output root '$out'"; exit 2; }
if [[ -z "${BIN:-}" ]]; then
    log "building $bin"
    cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
fi
log "check_input_formats '$name': clips=${clips[*]} out=$out fps=$fps run args: ${run_args[*]}"

# Compares run B with run A (both output dirs holding masks/ and detections.jsonl).
compare() {
    local label="$1" a="$2" b="$3"
    python3 - "$label" "$a" "$b" <<'EOF' | tee -a "$LOG"
import json, os, subprocess, sys
label, a, b = sys.argv[1:4]

def masks(d):
    # Raw gray bytes of every mask, in frame order (ffmpeg decodes the PNGs).
    names = sorted(os.listdir(os.path.join(d, "masks")))
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", os.path.join(d, "masks", "%06d.png"), "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return names, raw

def files_equal(p, q):
    with open(p, "rb") as f, open(q, "rb") as g:
        return f.read() == g.read()

na, ra = masks(a)
nb, rb = masks(b)
same_files = na == nb and all(files_equal(os.path.join(a, "masks", n), os.path.join(b, "masks", n)) for n in na)
binary = bytes([0] + [1] * 255)
ia = int.from_bytes(ra.translate(binary), "little")
ib = int.from_bytes(rb.translate(binary), "little")
inter, union = (ia & ib).bit_count(), (ia | ib).bit_count()
pa, pb = ia.bit_count(), ib.bit_count()
iou = inter / union if union else 1.0

def dets(d):
    recs = [json.loads(l) for l in open(os.path.join(d, "detections.jsonl")) if l.strip()]
    per = {}
    for r in recs:
        per.setdefault(r["frame"], set()).add((r["brand"], r["variant"], r["action"]))
    return recs, per

da, pa_ = dets(a)
db, pb_ = dets(b)
frames = sorted(set(pa_) | set(pb_))
same_sets = sum(pa_.get(f) == pb_.get(f) for f in frames)
jsonl_equal = files_equal(os.path.join(a, "detections.jsonl"), os.path.join(b, "detections.jsonl"))
print(f"{label}: masks byte-identical={same_files} ({len(na)} vs {len(nb)} files); binary mask IoU={iou:.4f} "
      f"(mask px {pa} vs {pb}, {union - inter} differ); detections.jsonl identical={jsonl_equal}; "
      f"records {len(da)} vs {len(db)}; frames with identical (brand, variant, action) sets {same_sets}/{len(frames)}")
EOF
}

for clip in "${clips[@]}"; do
    cn="$(basename "$clip")"
    d="$out/$cn"
    if [[ $resume -eq 1 && -f "$d/compared" ]]; then
        log "== $cn: already compared, skipping"
        continue
    fi
    [[ $resume -eq 1 ]] || rm -rf "${d:?}"
    mkdir -p "$d/in" "$d/gt"
    ln -sfn "$(realpath "$clip")" "$d/gt/$cn"
    frames="$clip/frames"
    size="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$frames/000000.png")"
    log "== $cn: ${size} frames from $frames"

    if [[ $resume -eq 1 && -f "$d/in/converted" ]]; then
        log "converted inputs present, reusing"
    else
    log "convert: rgb24 raw, y4m (4:2:0, BT.709 limited), nv12 raw + i420 raw (repacked from the y4m), rawvideo mkv"
    ffmpeg -nostdin -v error -y -framerate "$fps" -i "$frames/%06d.png" -f rawvideo -pix_fmt rgb24 "$d/in/clip.rgb" 2>&1 | tee -a "$LOG"
    ffmpeg -nostdin -v error -y -framerate "$fps" -i "$frames/%06d.png" -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
        -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -f yuv4mpegpipe "$d/in/clip.y4m" 2>&1 | tee -a "$LOG"
    ffmpeg -nostdin -v error -y -i "$d/in/clip.y4m" -f rawvideo -pix_fmt nv12 "$d/in/clip.nv12" 2>&1 | tee -a "$LOG"
    ffmpeg -nostdin -v error -y -i "$d/in/clip.y4m" -f rawvideo -pix_fmt yuv420p "$d/in/clip.i420" 2>&1 | tee -a "$LOG"
    ffmpeg -nostdin -v error -y -f rawvideo -pix_fmt nv12 -s "$size" -i "$d/in/clip.nv12" -f rawvideo -pix_fmt yuv420p "$d/in/nv12_back.i420" 2>&1 | tee -a "$LOG"
    if cmp -s "$d/in/clip.i420" "$d/in/nv12_back.i420"; then
        log "nv12 holds exactly the y4m's samples (nv12 -> yuv420p == y4m payload)"
    else
        log "WARNING: nv12 -> yuv420p differs from the y4m payload (repacking was not lossless)"
    fi
    rm -f "$d/in/nv12_back.i420"
    ffmpeg -nostdin -v error -y -i "$d/in/clip.y4m" -c:v rawvideo -pix_fmt yuv420p -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 "$d/in/clip.mkv" 2>&1 | tee -a "$LOG"
    head -c 120 "$d/in/clip.y4m" | head -n 1 | tee -a "$LOG"
    ffprobe -v error -select_streams v:0 -show_entries stream=pix_fmt,color_space,color_range -of csv=p=0 "$d/in/clip.mkv" 2>&1 | sed 's/^/mkv: /' | tee -a "$LOG"
    ls -l "$d/in" | tee -a "$LOG"
    touch "$d/in/converted"
    fi

    # run_one NAME STDIN_FILE|"" INPUT_ARGS...: fresh run into $d/NAME/<clip>; fails if the run did.
    run_one() {
        local v="$1" stdin="$2"; shift 2
        local o="$d/$v/$cn" st=0
        log "run $v: ${stdin:+cat $stdin | }brandmask run $*"
        if [[ -n "$stdin" ]]; then
            cat "$stdin" | "$bin" run "$@" --out "$o" --force "${run_args[@]}" >"$d/$v.log" 2>&1 || st=$?
        else
            "$bin" run "$@" --out "$o" --force "${run_args[@]}" >"$d/$v.log" 2>&1 || st=$?
        fi
        grep -E 'ms/frame|stage busy|error|Error|panick' "$d/$v.log" | tail -n 4 | tee -a "$LOG"
        log "$v exit status $st"
        [[ $st -eq 0 ]]
    }

    # run_variant NAME STDIN_FILE|"" INPUT_ARGS...: run_one (unless resumed and done), then eval.
    run_variant() {
        local v="$1" stdin="$2"; shift 2
        local o="$d/$v/$cn"
        if [[ $resume -eq 1 && -f "$o/DONE" ]]; then
            # The runner writes DONE after all its output.
            log "$v: finished earlier, skipping the run"
            [[ -f "$d/eval_$v/metrics.md" ]] && return 0
        else
            rm -rf "${d:?}/$v" "$d/eval_$v"
            run_one "$v" "$stdin" "$@" || return 0
        fi
        "$bin" eval --gt "$d/gt" --pred "$d/$v" --out "$d/eval_$v" --previews 0 >"$d/eval_$v.log" 2>&1 || log "$v: eval failed (see $d/eval_$v.log)"
        grep -E '^\| (all|flat >=80px) ' "$d/eval_$v.log" | head -n 2 | sed "s/^/$v /" | tee -a "$LOG"
    }

    run_variant png "" --input "$frames" --fps "$fps"
    run_variant rgb24_raw "" --input "$d/in/clip.rgb" --raw "$size:rgb24:$fps"
    run_variant y4m "" --input "$d/in/clip.y4m"
    run_variant y4m_stdin "$d/in/clip.y4m" --input -
    run_variant nv12_stdin "$d/in/clip.nv12" --input - --raw "$size:nv12:$fps"
    run_variant mkv_i420 "" --input "$d/in/clip.mkv"
    run_variant mkv_rgb "" --input "$d/in/clip.mkv" --ffmpeg-rgb

    log "compare with png"
    for v in rgb24_raw y4m y4m_stdin nv12_stdin mkv_i420 mkv_rgb; do
        if [[ -f "$d/$v/$cn/detections.jsonl" ]]; then compare "$cn $v vs png" "$d/png/$cn" "$d/$v/$cn"; fi
    done
    log "compare YUV layouts with y4m (same samples)"
    for v in y4m_stdin nv12_stdin mkv_i420; do
        if [[ -f "$d/$v/$cn/detections.jsonl" ]]; then compare "$cn $v vs y4m" "$d/y4m/$cn" "$d/$v/$cn"; fi
    done
    if [[ -f "$d/mkv_rgb/$cn/detections.jsonl" ]]; then compare "$cn mkv_rgb vs y4m" "$d/y4m/$cn" "$d/mkv_rgb/$cn"; fi
    log "drop converted inputs of $cn"
    rm -f "$d/in/clip.rgb" "$d/in/clip.y4m" "$d/in/clip.nv12" "$d/in/clip.i420" "$d/in/clip.mkv" "$d/in/converted"
    touch "$d/compared"
done
log "done"
