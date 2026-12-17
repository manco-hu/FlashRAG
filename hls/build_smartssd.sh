#!/usr/bin/env bash
set -eo pipefail

base=${SMARTSSD_BACKUP_ROOT:-/mnt/smartssd/system-backup-20260824/rootfs}
settings=${VITIS_SETTINGS:-"$base/opt/tools/Xilinx/Vitis/2021.2/settings64.sh"}
platform_dir="$base/opt/xilinx/platforms/xilinx_u2_gen3x4_xdma_gc_2_202110_1"
platform=${PLATFORM:-"$platform_dir/xilinx_u2_gen3x4_xdma_gc_2_202110_1.xpfm"}
part=xcku15p-ffva1156-2LV-e
clock=${KERNEL_MHZ:-200}

if [[ $(uname -m) != x86_64 ]]; then
    echo 'Run this script inside x86_64 Linux with access to Vitis 2021.2 and the project.' >&2
    exit 2
fi
if [[ ! -r $settings || ! -r $platform ]]; then
    echo 'Set VITIS_SETTINGS to settings64.sh and PLATFORM to the complete SmartSSD platform .xpfm.' >&2
    exit 2
fi
if [[ ! -r $(dirname "$platform")/hw/hw.xsa ]]; then
    echo 'Copy the entire SmartSSD development platform directory, including hw/hw.xsa.' >&2
    exit 2
fi
platform=$(realpath "$platform")
script_dir=$(dirname "$(realpath "$0")")

source "$settings"
if ! command -v vitis_hls || ! command -v v++; then
    echo 'Vitis and Vitis HLS are required.' >&2
    exit 2
fi
v++ --version

cd "$script_dir"
make cosim HLS_PART="$part" KERNEL_MHZ="$clock"
make hw PLATFORM="$platform" KERNEL_MHZ="$clock"
test -s build/fpga_pq_filter.xclbin
sha256sum build/fpga_pq_filter.xclbin
