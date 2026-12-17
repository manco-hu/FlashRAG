#!/usr/bin/env bash
set -euo pipefail
umask 027
[[ $EUID == 0 && -n ${SUDO_USER:-} && $SUDO_USER != root ]] || {
    printf 'Run with sudo from the Nano user account.\n' >&2
    exit 1
}
test_user=$SUDO_USER
test_group=$(id -gn "$test_user")
user_dir=$(getent passwd "$test_user" | cut -d: -f6)
r3="$user_dir/programmes/smartssd-p2p-kernel/rev3"
app="$r3/p2p-validation/p2p_smoke"
repo="$user_dir/programmes/FlashRAG/smartssd-design2"
image="$repo/hls/build/fpga_pq_filter.xclbin"
sdk="$user_dir/.local/opt/smartssd-xrt-202120.2.12.427/sdk"
code=/mnt/smartssd/flashrag-design2-pq64/pq_codes.bin
metadata=/mnt/smartssd/flashrag-design2-pq64/shard_meta.json
device=0007:04:00.1
state=/var/lib/smartssd-r3
boot_id=$(cat /proc/sys/kernel/random/boot_id)
mode=${1:-initial}
[[ $mode == initial || $mode == after-reboot ]]

exec 9>/run/lock/smartssd-r3-p2p-validation.lock
flock -n 9
out=$(mktemp -d "$state/p2p-$mode.XXXXXXXX")
chgrp "$test_group" "$out"
chmod 2750 "$out"
exec > >(tee -a "$out/run.log") 2>&1
step=preflight
trap 'rc=$?; if (( rc )); then printf "STOP step=%s status=%s at %s\n" "$step" "$rc" "$(date -Is)"; fi' EXIT
printf 'Report %s\n' "$out"
printf '\nBoot %s (%s) at %s\n' "$boot_id" "$mode" "$(date -Is)"

[[ $(uname -r) == 5.15.199-tegra-smartssd-p2p-r3 ]]
grep -Fw 'pci=pcie_bus_perf,disable_acs_redir=0007:02:01.0' /proc/cmdline
for feature in PCI_P2PDMA DEV_PAGEMAP_OPS ARM_SMMU; do
    zgrep -qx "CONFIG_$feature=y" /proc/config.gz
done
printf '%s  %s\n' 2021a208cb8f543c0190a171678e5aee352b8d0d9721816314c2d7198c5ac5af "$image" |
    sha256sum -c -
test -x "$app"
read -r baseline < "$r3/acs-route/current-baseline"
if [[ $mode == after-reboot ]]; then
    test "$boot_id" != "$(cat "$state/p2p-pre-reboot-id")"
    python3 "$r3/acs-route/r3-acs-route.py" after "$out/route-before-xrt.json" --before "$baseline/before.json"
fi

health() {
    systemctl is-active display-manager ssh nvfancontrol
    if ps -eLo stat,comm | awk '$1 ~ /^D/ && $2 ~ /Xorg|nvidia-modeset|nvfancontrol/ { print; stuck=1 } END { exit !stuck }'; then
        printf 'A desktop or thermal thread is blocked.\n' >&2
        return 1
    fi
}
boot_errors='PCIE_C7_SLV_TIMEOUT_STATUS|EMEM.*decode error|arm-smmu.*(fault|F_EVENT)|Kernel panic|\bOops:|\bBUG:|Call trace:|[Rr][Cc][Uu].*stall|[Ss]oft lockup|nvme .*I/O.*timeout|tegra-bpmp.*(failed to transfer|timeout)|thermal.*failed to read'
step_errors="$boot_errors|0007:.*(AER:.*error|PCIe Bus Error)|PCI P2PDMA: no on-switch route|xclmgmt.*(Critical temperature|requires pci hot reset)|map P2P BAR offset .* failed"
health
dmesg --color=never > "$out/boot-before.log"
if grep -aiE "$boot_errors" "$out/boot-before.log"; then
    printf 'The boot already contains a hardware or kernel error.\n' >&2
    exit 1
fi
grep -F '0007:02:01.0: disabled ACS redirect' "$out/boot-before.log"

mark() {
    step=$1
    marker="smartssd-p2p-$boot_id-$(basename "$out")-$step"
    printf '<5>%s\n' "$marker" > /dev/kmsg
    printf '\n%s %s\n' "$(date -Is)" "$step"
}
inspect_step() {
    dmesg --color=never | awk -v mark="$marker" \
        'ready{print} index($0,mark){ready=1} END{if (!ready) exit 1}' > "$out/$step-kernel.log"
    if grep -aiE "$step_errors" "$out/$step-kernel.log"; then
        printf 'Unexpected kernel message. Stop here.\n' >&2
        return 1
    fi
    health
}
run_test() {
    local rc=0
    runuser -u "$test_user" -- env XILINX_XRT="$sdk" LD_LIBRARY_PATH="$sdk/lib" \
        stdbuf -oL -eL timeout --kill-after=10s 75s "$app" "$device" "$image" "$@" \
        2>&1 | while IFS= read -r line; do
            printf '%s\n' "$line"
            printf '<5>smartssd-p2p-host[%s] %s\n' "$step" "$line" > /dev/kmsg
        done | tee "$out/$step-host.log" || rc=$?
    inspect_step
    return "$rc"
}
mark xrt
/usr/local/lib/smartssd-r3/load-xrt.sh
python3 "$r3/acs-route/r3-acs-route.py" bound "$out/route-bound.json" --before "$baseline/before.json"
inspect_step

step=input-preflight
stat -- "$code" "$metadata" >/dev/null
mount_source=$(findmnt --first-only -n -o SOURCE -t ext4,xfs -T "$code")
namespace=$(lsblk -ndo PKNAME -- "$mount_source")
test -n "$namespace"
case "$(readlink -f "/sys/class/block/$namespace/device")" in
    */0007:03:00.0/*) ;;
    *) printf 'PQ codes are on an unexpected controller.\n' >&2; exit 1 ;;
esac
layout=$(python3 - "$code" "$metadata" <<'PY'
import json
import os
import sys

with open(sys.argv[2]) as stream:
    index = json.load(stream)
shard = next(item for item in index["lists"] if item["list_id"] == 0)
assert shard["rows"] == 20595 and index["code_bytes"] == 64
start, length = shard["code_offset"], shard["aligned_bytes"]
assert start % 4096 == length % 4096 == 0
assert length == 1318912
with open(sys.argv[1], "rb") as stream:
    fd = stream.fileno()
    assert os.fstat(fd).st_size >= start + length
    assert os.lseek(fd, start, os.SEEK_DATA) == start
    assert os.lseek(fd, start, os.SEEK_HOLE) >= start + length
print(start, shard["rows"], shard["list_id"], length)
PY
)
read -r offset full_rows list_id full_bytes <<< "$layout"
printf 'Input %s on %s, list %s, %s rows, %s aligned bytes\n' "$code" "$mount_source" "$list_id" "$full_rows" "$full_bytes"
mark xclbin
run_test --load-only
grep -Fx 'Loaded xclbin and opened fpga_pq_filter' "$out/$step-host.log"
grep -iF 'Loaded xclbin d5a65740-b231-9f2e-cd73-c1ddf8e75b74' "$out/$step-kernel.log"
mark allocation-4k
run_test --alloc-only
grep -Fx 'Allocated and mapped a 4096-byte P2P buffer' "$out/$step-host.log"
grep -F 'released P2P mem chunk' "$out/$step-kernel.log"

transfer() {
    local label=$1 rows=$2 bytes=$3
    mark "$label"
    run_test "$code" "$offset" "$rows" "$list_id"
    grep -Fx 'P2P and sparse output match the CPU reference' "$out/$step-host.log"
    grep -E "^p2p_bytes=$bytes " "$out/$step-host.log"
    if [[ $label == transfer-4k ]]; then
        grep -F 'nvme 0007:03:00.0: PCI P2PDMA via peer BAR on 0007:04:00.1' "$out/$step-kernel.log"
    fi
    if (( rows == full_rows )); then
        grep -E '(^|[[:space:]])records=19185([[:space:]]|$)' "$out/$step-host.log"
    fi
    printf 'PASS %s\n' "$label"
    # Persist successful stage evidence before submitting another DMA request.
    sync -f "$out"
}
transfer transfer-4k 64 4096
if [[ $mode == initial ]]; then
    transfer transfer-64k 1024 65536
    transfer transfer-256k 4096 262144
    transfer transfer-1m 16384 1048576
fi
transfer transfer-full "$full_rows" "$full_bytes"
repeat=3
if [[ $mode == initial ]]; then
    repeat=5
fi
for ((iteration=1; iteration<=repeat; iteration++)); do
    transfer "repeat-full-$iteration" "$full_rows" "$full_bytes"
done
printf 'PASS all %s P2P checks\n' "$mode"
journalctl --sync
if [[ $mode == initial ]]; then
    printf '%s\n' "$boot_id" > "$state/p2p-pre-reboot-id"
    printf '\nFor reboot validation, keep the SmartSSD powered, save open work, and select SmartSSD P2P route test R3 at boot.\n'
    read -rp 'Type yes to test normal reboot: ' answer
    if [[ $answer == yes ]]; then
        dmesg -n 7
        systemctl reboot
    fi
fi
