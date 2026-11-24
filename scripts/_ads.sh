#!/usr/bin/env bash
# Shared setup for the YouTube ad set (scripts/ads_*.sh). Source after `set -euo pipefail`.
# ADS = the NAS directory shoeless@192.168.1.14:/home/adfucker-ads, mounted as X: by SSHFS-Win.
source "$(dirname "${BASH_SOURCE[0]}")/_job.sh"
ADS_DRIVE=X:
ADS_UNC='\\sshfs.kr\shoeless@192.168.1.14\home\adfucker-ads'
ADS=${ADS:-/x}
ads_mount() {
    [[ -f /x/picked.tsv || -d /x/videos ]] && return 0
    MSYS_NO_PATHCONV=1 "/c/Program Files (x86)/WinFsp/bin/launchctl-x64.exe" start sshfs.kr ads "${ADS_UNC#\\}" "$ADS_DRIVE" > /dev/null 2>&1 || true
    sleep 2
    [[ -d /x/candidates ]] || { echo "NAS ad dir not mounted at $ADS_DRIVE ($ADS_UNC)" >&2; return 1; }
}
