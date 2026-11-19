#!/usr/bin/env bash
# Shared helpers: the native Windows (DX12) build. Source after _job.sh (uses log, BM_ROOT,
# WIN_HOME). Call win_init first.
#
# The repo itself lives on Windows now, so by default everything builds and runs in place
# (WIN_DEST = the repo). A separate WIN_DEST is only used for builds of an older revision
# (win_build REV), e.g. the "before" binary of a demo; data is then copied there.

# win_init [DEST]: sets WIN_DEST (default: the repo) and CARGO_EXE.
win_init() {
    WIN_DEST="${1:-$BM_ROOT}"
    CARGO_EXE="$(command -v cargo || echo "$WIN_HOME/.cargo/bin/cargo.exe")"
    [[ -x "$CARGO_EXE" ]] || { log "no cargo at $CARGO_EXE (install rustup)"; exit 1; }
    mkdir -p "$WIN_DEST"
}

_win_in_place() { [[ "$(cd "$WIN_DEST" && pwd)" == "$BM_ROOT" ]]; }

# Sources into a separate WIN_DEST (no-op in place).
win_sync_sources() {
    _win_in_place && return 0
    rm -rf "$WIN_DEST/crates"
    cp -r "$BM_ROOT/Cargo.toml" "$BM_ROOT/Cargo.lock" "$BM_ROOT/crates" "$WIN_DEST/"
}

# win_sync_data PATH...: mirror repo-relative data paths into a separate WIN_DEST (no-op in place).
win_sync_data() {
    _win_in_place && return 0
    local p
    for p in "$@"; do
        mkdir -p "$WIN_DEST/$(dirname "$p")"
        rm -rf "${WIN_DEST:?}/$p"
        cp -r "$BM_ROOT/$p" "$WIN_DEST/$p"
    done
}

# win_get PATH...: copy repo-relative results from a separate WIN_DEST back (no-op in place).
win_get() {
    _win_in_place && return 0
    local p
    for p in "$@"; do
        mkdir -p "$BM_ROOT/$(dirname "$p")"
        rm -rf "${BM_ROOT:?}/$p"
        cp -r "$WIN_DEST/$p" "$BM_ROOT/$p"
    done
}

# win_get PATH...: copy repo-relative results from a separate WIN_DEST back (no-op in place).
win_get() {
    _win_in_place && return 0
    local p
    for p in "$@"; do
        mkdir -p "$BM_ROOT/$(dirname "$p")"
        rm -rf "${BM_ROOT:?}/$p"
        cp -r "$WIN_DEST/$p" "$BM_ROOT/$p"
    done
}

# win_get PATH...: copy repo-relative results from a separate WIN_DEST back (no-op in place).
win_get() {
    _win_in_place && return 0
    local p
    for p in "$@"; do
        mkdir -p "$BM_ROOT/$(dirname "$p")"
        rm -rf "${BM_ROOT:?}/$p"
        cp -r "$WIN_DEST/$p" "$BM_ROOT/$p"
    done
}

win_msvc_ready() {
    local vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" path
    [[ -x "$vswhere" ]] || return 1
    path="$("$vswhere" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>/dev/null | tr -d '\r')"
    [[ -n "$path" ]] || return 1
    ! tasklist.exe 2>/dev/null | grep -qiE '^(vs_buildtools|vs_setup_bootstrapper|vs_installer)\.exe'
}

win_wait_msvc() {
    until win_msvc_ready; do
        log "waiting for the MSVC build tools install to finish"
        sleep 30
    done
}

# win_cargo ARGS...: cargo in WIN_DEST on DX12; set WGPU_ADAPTER_NAME to pick the GPU.
win_cargo() {
    (cd "$WIN_DEST" && CARGO_TERM_COLOR=never WGPU_BACKEND=dx12 WGPU_DX12_COMPILER="${WGPU_DX12_COMPILER:-dxc}" "$CARGO_EXE" "$@")
}

# win_dxc [PROFILE]: put the Windows SDK's DXC (dxcompiler.dll + dxil.dll) next to the binaries
# of PROFILE (default release; deps/ too, for tests and benches). DXC (WGPU_DX12_COMPILER=dxc,
# the default; fxc to compare) cuts Burn's warm-up from ~155 s with FXC to ~35 s. (DXC exposes
# subgroups, whose CubeCL kernels were wrong on DX12; GpuContext leaves them out there.)
# No-op when no SDK DXC is installed.
win_dxc() {
    local profile=${1:-release} sdk d dll
    sdk=$(ls -d "/c/Program Files (x86)/Windows Kits/10/bin/"10.*/x64 2>/dev/null | sort -V | tail -n 1)
    [[ -n $sdk && -f "$sdk/dxcompiler.dll" ]] || { log "no Windows SDK dxcompiler.dll; DX12 uses FXC (slow shader compiles)"; return 0; }
    for d in "$WIN_DEST/target/$profile" "$WIN_DEST/target/$profile/deps"; do
        mkdir -p "$d"
        for dll in dxcompiler.dll dxil.dll; do
            [[ -f "$d/$dll" ]] || cp "$sdk/$dll" "$d/" 2>/dev/null || true
        done
    done
}

# win_build [REV]: build the release CLI (in place, or for git revision REV in a separate
# WIN_DEST, which must then not be the repo) with DXC next to it.
win_build() {
    local rev=${1:-}
    if [[ -n $rev ]]; then
        _win_in_place && { log "win_build $rev: needs a WIN_DEST other than the repo"; return 1; }
        rm -rf "$WIN_DEST/crates"
        git -C "$BM_ROOT" archive "$rev" Cargo.toml Cargo.lock crates | tar -x -C "$WIN_DEST"
    else
        win_sync_sources
    fi
    log "build (release) in $WIN_DEST ${rev:+at $rev}"
    win_cargo build --release -q -p brandmask-cli 2>&1 | tr -d "\r" | { grep -v "^ *Compiling" || true; } | tee -a "$LOG"
    win_dxc release
    [[ -f "$WIN_DEST/target/release/brandmask.exe" ]] || { log "build FAILED"; return 1; }
}

# win_bm ARGS...: the built brandmask.exe in WIN_DEST on DX12. stdin passes through.
win_bm() {
    (cd "$WIN_DEST" && WGPU_BACKEND=dx12 WGPU_DX12_COMPILER="${WGPU_DX12_COMPILER:-dxc}" ./target/release/brandmask.exe "$@")
}
