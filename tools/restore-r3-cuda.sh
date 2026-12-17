#!/usr/bin/env bash
# Recover Tegra DRM on the Nano R3 image without unbinding any active device.
set -euo pipefail
[[ $(uname -r) == 5.15.199-tegra-smartssd-p2p-r3 ]] || {
    echo 'This repair is only for the SmartSSD P2P R3 kernel.' >&2
    exit 2
}
devices=(15340000.vic 15480000.nvdec 15380000.nvjpg 15540000.nvjpg 15a50000.ofa)
base=/sys/bus/platform
admin=()
if (( EUID != 0 )); then admin=(sudo); fi
if [[ ${1:-} == --boot ]]; then
    # Wait for the platform drivers, without depending on GPU power policy.
    for ((i=0; i<30; i++)); do
        if [[ -e $base/drivers/tegra-vic/bind && -e $base/drivers/tegra-nvdec/bind &&
              -e $base/drivers/tegra-nvjpg/bind && -e $base/drivers/tegra-ofa/bind ]]; then
            break
        fi
        sleep 1
    done
fi
for dev in "${devices[@]}"; do
    drv="tegra-${dev#*.}"
    [[ -d $base/devices/$dev && -e $base/drivers/$drv/bind ]]
    grep -Fq "nvidia,tegra234-${dev#*.}" "$base/devices/$dev/modalias"
    [[ ! -L $base/devices/$dev/driver || $base/devices/$dev/driver -ef $base/drivers/$drv ]]
done
if [[ ! -d /sys/module/governor_userspace || ! -e /sys/bus/host1x/devices/drm ]]; then
    echo 'Load governor_userspace and bind only the five missing Tegra clients on R3.'
    "${admin[@]}" modprobe governor_userspace
    [[ -d /sys/module/governor_userspace ]]
    for dev in "${devices[@]}"; do
        drv="tegra-${dev#*.}"
        if [[ ! -L $base/devices/$dev/driver ]]; then
            echo "Binding $dev to $drv"
            printf '%s' "$dev" | "${admin[@]}" tee "$base/drivers/$drv/bind" >/dev/null
        fi
        [[ $base/devices/$dev/driver -ef $base/drivers/$drv ]]
    done
fi
ls -ld /sys/bus/host1x/devices/drm/drm/renderD*
if [[ ${1:-} == --boot ]]; then exit 0; fi
udevadm settle --timeout=10
python3 - <<'PY'
import ctypes
cuda = ctypes.CDLL("libcuda.so.1")
rc = cuda.cuInit(0)
print(f"cuInit(0) = {rc}")
if rc:
    raise SystemExit(1)
count = ctypes.c_int()
if cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
    raise SystemExit("No CUDA device")
print(f"CUDA device count = {count.value}")
PY
