#!/usr/bin/env bash
# Stage-1 round with movie backgrounds (synth --movies): logos are rendered as overlays only,
# the movie frames are streamed from the Plex server whenever a clip is used, so no movie frame
# is stored. Steps (each resumable):
#   1. movie lists data/footage/movies_{train,test}.tsv (ml/plex_movies.py; token in
#      ~/.config/brandmask/plex_token) unless present; sources are files on M:, the NAS share
#      mounted by SSHFS-Win (scripts/_job.sh movie_mount; key login as shoeless)
#   2. synth s1m_train_fg (1600 clips, seed 1404, movies_train) and s1m_val_fg (60 clips, seed
#      1505, movies_test): overlays + ground truth (as scripts/seg_synth.sh: 400 distractor
#      templates, up to 4 per clip)
#   3. only with --bg-ignore: bg-ignore on both (confident known brands in the movies ->
#      gt_ignore). Off by default: spot checks of its regions on the first run were all false
#      positives (a lamp, a hand, glasses, a face), i.e. the hard negatives this round is for.
#   4. seg-pack s1m_train_fg (--prune: overlays deleted once packed) and s1m_val_fg (--inst)
#   5. train RUN (default s1_d) on s1_train_fg + s1_train_proc + s1m_train_fg, val s1_val_fg,
#      the s1_c recipe (arch s1, batch 24, 90 x 500 steps); export
# Usage: scripts/movie_round.sh [--run s1_d] [--max-movies 80] [--server http://192.168.1.14:32400] [--bg-ignore]
# Window brandmask:movie-round, log logs/movie-round.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window movie-round "$@"

run=s1_d; max_movies=80; server=http://192.168.1.14:32400; bg_ignore=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run) run="$2"; shift 2 ;;
        --max-movies) max_movies="$2"; shift 2 ;;
        --server) server="$2"; shift 2 ;;
        --bg-ignore) bg_ignore=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
bm=target/release/brandmask

log "build brandmask (release)"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"

if [[ ! -s data/footage/movies_train.tsv || ! -s data/footage/movies_test.tsv ]]; then
    log "movie lists from $server (max $max_movies)"
    movie_mount
    "$PY" ml/plex_movies.py --server "$server" --out data/footage --max "$max_movies" --path-map "/volume1/media/Plex/Movies=M:" 2>&1 | tee -a "$LOG"
fi
log "movies: $(grep -vc '^#' data/footage/movies_train.tsv) train, $(grep -vc '^#' data/footage/movies_test.tsv) test"
# Movie files on the NAS through SSHFS-Win (much faster than Plex's HTTP server, which refuses
# concurrent range requests); mounted here when the lists point there.
if grep -q "M:/" data/footage/movies_train.tsv; then movie_mount; fi

synth() {
    local name=$1 clips=$2 seed=$3 list=$4
    local have; have=$(find "data/synth/$name" -maxdepth 2 -name DONE -path "*/clip_*" 2>/dev/null | wc -l || true)
    if [[ "$have" -ge "$clips" ]]; then log "$name: all $clips clips done"; return; fi
    log "synth $name: $clips clips, seed $seed, movies $list ($have done)"
    "$bm" synth --library data/library_bench --out "data/synth/$name" --clips "$clips" --frames 4 --seed "$seed" \
        --distractors 400 --distractors-max 4 --movies "$list" 2>&1 | grep --line-buffered -v " done: " | tee -a "$LOG"
}
packed() { [[ -f "data/seg1_cache/packs/$1/index.json" ]]; }

packed s1m_train_fg || synth s1m_train_fg 1600 1404 data/footage/movies_train.tsv
packed s1m_val_fg || synth s1m_val_fg 60 1505 data/footage/movies_test.tsv

ign=()
[[ $bg_ignore == 1 ]] && ! packed s1m_train_fg && ign+=(data/synth/s1m_train_fg)
[[ $bg_ignore == 1 ]] && ! packed s1m_val_fg && ign+=(data/synth/s1m_val_fg)
if [[ ${#ign[@]} -gt 0 ]]; then
    log "bg-ignore ${ign[*]}: waiting for the GPU lock"
    with_gpu_lock "$bm" bg-ignore --sets "${ign[@]}" 2>&1 | grep --line-buffered -v libEGL | tee -a "$LOG"
    log "GPU lock released"
fi

scripts/seg_train.sh pack --prune s1m_train_fg=data/synth/s1m_train_fg
scripts/seg_train.sh pack --inst s1m_val_fg=data/synth/s1m_val_fg

f=$(c_free_gb)
log "C: ${f} GB free"
scripts/seg_train.sh train --run "$run" --train "s1_train_fg s1_train_proc s1m_train_fg" --val s1_val_fg --arch s1 --batch 24 --epochs 90 --steps-per-epoch 500
scripts/seg_train.sh export --run "$run" --ref-frames "data/synth/eval2_fg/clip_0000/frames/000000.png data/synth/eval_long_fg/clip_0012/frames/000000.png"
log "done"
