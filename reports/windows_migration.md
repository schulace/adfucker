# Moving brandmask from WSL to Windows (plan, 2026-11-18)

Why: GPU work through WSL's GL->D3D12 layer crashed the WSL VM twice in one evening (the GPU
adapter disappeared, `dxgkio_query_adapter_info: Ioctl failed: -2`), and every GPU job already
had a native Windows path. Target: everything lives and runs on Windows.

## Order

1. Finish in WSL (done when this file is committed): everything committed and merged into
   master; the `two-stage` worktree removed (28 GB build folder).
2. Compact the WSL disk (~60-90 GB back on C:): admin PowerShell,
   `powershell -ExecutionPolicy Bypass -File $HOME\compact-wsl.ps1` (shuts WSL down).
3. Copy (from a fresh WSL session, last time WSL is needed):
   - repo with full git history: `git clone --mirror` is not enough (untracked data), so copy the
     working tree: `rsync -a --exclude target --exclude .claude/worktrees` from
     `/home/schulace/prog/adfucker` to `/mnt/c/Users/schulace/prog/adfucker` (NTFS),
     `-L` for data/ (WSL symlinks such as data/synth/demo_long/clip_* -> eval_long_fg; Windows
     cannot follow them; ~1.5 GB duplicated, fine).
   - data: data/ is ~28 GB (synth 19, footage 3.4, runs 2.9, seg1_cache 2.4, ...). The ML caches
     (packs, shards, checkpoints) already live on Windows (%USERPROFILE%\brandmask-ml).
   - Claude Code memory: ~/.claude/projects/-home-schulace-prog-adfucker/memory ->
     %USERPROFILE%\.claude\projects\C--Users-schulace-prog-adfucker\memory (paths in the notes
     updated: /home/schulace/... -> C:\Users\schulace\..., sshfs mount, tmux).
   - the NAS key: ~/.ssh/id_ed25519 (key login as shoeless) -> %USERPROFILE%\.ssh.
4. Windows tools (winget; UAC prompts): `winget install Gyan.FFmpeg`, `winget install WinFsp.WinFsp`,
   `winget install SSHFS-Win.SSHFS-Win` (NAS movies as a drive: `\\sshfs.k\shoeless@192.168.1.14\..\..\media\Plex\Movies`
   or a mapped letter). Already present: Git for Windows (Git Bash), Python 3.12 + the training
   venv (%USERPROFILE%\brandmask-ml\venv), Rust (cargo.exe) + MSVC build tools, Windows SDK DXC,
   OpenSSH, winget.
5. Open Claude Code in C:\Users\schulace\prog\adfucker; port the scripts (below); first checks:
   `cargo test` (DX12), the 30 s benchmark, one demo video.

## Script port (bash under Git Bash)

| WSL-specific | Windows replacement |
|---|---|
| tmux windows (`_tmux.sh in_tmux_window`) | background jobs of the Claude session / `start` a console; logs stay in logs/ |
| `flock logs/gpu.lock` | lock directory (`mkdir logs/gpu.lock.d` loop) in a small helper |
| `rsync` | `cp -r` / robocopy (Git Bash has no rsync) |
| `wslpath -w`, `cmd.exe /c echo %USERPROFILE%` | `cygpath -w`, `$USERPROFILE` |
| `_windows.sh` sync to %USERPROFILE%\brandmask-* + `cargo.exe` | build in place (`cargo build --release`), WGPU_BACKEND=dx12, DXC next to target/ |
| WGPU_BACKEND=gl + Mesa d3d12 env | gone (DX12 native) |
| sshfs ~/mnt/plex | SSHFS-Win drive; movie lists' sources rewritten to it |
| llvmpipe software runs (BM_SOFT) | WARP is the DX12 software adapter if ever needed |

Python under ml/ already runs in the Windows venv (scripts called it through interop).

## Status (2026-11-19)

Done on Windows: repo + data copied; scripts ported (scripts/_job.sh replaces _tmux.sh: job tabs in
the Windows Terminal window "brandmask", GPU lock logs/gpu.lock.d, DX12 + DXC env, M: movie share;
_windows.sh builds in place); movie sources rewritten to M:/; movie fetch timeout is a watchdog
thread (no coreutils `timeout`). Verified: `cargo test --release --workspace` on DX12 (129 passed,
0 failed); bench30s run2 mean 18.4 ms (median 17.9, p90 23.5, p99 34.1) = WSL-era numbers; movie
demo (reports/demo/before_after_port.mp4) identical to the last WSL-era build.
Notes: DXC makes the retired `run` pipeline ~3x slower than FXC (run2 is faster with DXC, so DXC
stays). The system SSD logged bad blocks during this move (two crashes): keep disk-heavy jobs serial.
Left: delete the WSL copy once nothing else is needed from it.
