#!/usr/bin/env bash
# Shared helpers: drive the Windows-native (DX12) build from WSL through interop.
# Source after _tmux.sh (uses `log`). Call win_init first.
#
# Sources and data are copied to a Windows-local folder: building over \\wsl.localhost is
# slow and would share target/ with the Linux build. Env vars reach the .exe via WSLENV.

# win_init [DEST]: sets WIN_HOME, WIN_DEST (default %USERPROFILE%\brandmask-bench), CARGO_EXE.
win_init() {
    WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
    WIN_DEST="${1:-$WIN_HOME/brandmask-bench}"
    CARGO_EXE="$WIN_HOME/.cargo/bin/cargo.exe"
    [[ -x "$CARGO_EXE" ]] || { log "no cargo.exe at $CARGO_EXE (install rustup on Windows)"; exit 1; }
    mkdir -p "$WIN_DEST"
}

# Sources without -t: changed files get a fresh mtime, so cargo on Windows rebuilds them.
win_sync_sources() {
    rsync -r --checksum --delete Cargo.toml Cargo.lock crates "$WIN_DEST/"
}

# win_sync_data PATH...: mirror each repo-relative data path to the same place under WIN_DEST.
win_sync_data() {
    local p
    for p in "$@"; do
        mkdir -p "$WIN_DEST/$(dirname "$p")"
        # -L: worktrees link data/ entries to the main checkout; Windows cannot follow WSL
        # symlinks, so copy what they point to.
        rsync -aL --delete "$p" "$WIN_DEST/$(dirname "$p")/"
    done
}

win_msvc_ready() {
    local vswhere="/mnt/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" path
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

# win_cargo ARGS...: cargo.exe in WIN_DEST on DX12; set WGPU_ADAPTER_NAME to pick the GPU.
win_cargo() {
    # cwd under /mnt/c is translated to the matching Windows directory for the .exe
    (cd "$WIN_DEST" && CARGO_TERM_COLOR=never WGPU_BACKEND=dx12 WGPU_DX12_COMPILER="${WGPU_DX12_COMPILER:-dxc}" WSLENV="${WSLENV:+$WSLENV:}CARGO_TERM_COLOR:WGPU_BACKEND:WGPU_ADAPTER_NAME:WGPU_DX12_COMPILER:BRANDMASK_SUBGROUPS" "$CARGO_EXE" "$@")
}

# win_dxc [PROFILE]: put the Windows SDK's DXC (dxcompiler.dll + dxil.dll) next to the Windows
# binaries of PROFILE (default release; deps/ too, for tests and benches). win_cargo selects DXC
# (WGPU_DX12_COMPILER, default dxc; fxc to compare): Burn's warm-up drops from ~155 s with FXC to
# ~35 s. (DXC exposes subgroups, whose CubeCL kernels were wrong on DX12; GpuContext leaves the
# subgroup features out there.) No-op when no SDK DXC is installed.
win_dxc() {
    local profile=${1:-release} sdk dir d
    sdk=$(ls -d "/mnt/c/Program Files (x86)/Windows Kits/10/bin/"10.*/x64 2>/dev/null | sort -V | tail -n 1)
    [[ -n $sdk && -f "$sdk/dxcompiler.dll" ]] || { log "no Windows SDK dxcompiler.dll; DX12 uses FXC (slow shader compiles)"; return 0; }
    for d in "$WIN_DEST/target/$profile" "$WIN_DEST/target/$profile/deps"; do
        mkdir -p "$d"
        for dll in dxcompiler.dll dxil.dll; do
            [[ -f "$d/$dll" ]] || cp "$sdk/$dll" "$d/" 2>/dev/null || true
        done
    done
}

# win_build [REV]: sync the sources (of the working tree, or of git revision REV) into WIN_DEST
# and build the release CLI there with DXC next to it. Data is synced separately (win_sync_data).
win_build() {
    local rev=${1:-}
    if [[ -n $rev ]]; then
        local tmp
        tmp=$(mktemp -d)
        git archive "$rev" Cargo.toml Cargo.lock crates | tar -x -C "$tmp"
        rsync -r --checksum --delete "$tmp/Cargo.toml" "$tmp/Cargo.lock" "$tmp/crates" "$WIN_DEST/"
        rm -rf "$tmp"
    else
        win_sync_sources
    fi
    log "build (Windows, release) in $WIN_DEST ${rev:+at $rev}"
    win_cargo build --release -q -p brandmask-cli 2>&1 | tr -d "\r" | { grep -v "^ *Compiling" || true; } | tee -a "$LOG"
    win_dxc release
    [[ -f "$WIN_DEST/target/release/brandmask.exe" ]] || { log "Windows build FAILED"; return 1; }
}
# win_bm ARGS...: the built brandmask.exe in WIN_DEST on DX12 (paths in ARGS: Windows form, or
# relative to WIN_DEST). stdin passes through (e.g. a composed Y4M stream).
win_bm() {
    (cd "$WIN_DEST" && WGPU_BACKEND=dx12 WGPU_DX12_COMPILER="${WGPU_DX12_COMPILER:-dxc}" WSLENV="${WSLENV:+$WSLENV:}WGPU_BACKEND:WGPU_ADAPTER_NAME:WGPU_DX12_COMPILER:BRANDMASK_SUBGROUPS" ./target/release/brandmask.exe "$@")
}
