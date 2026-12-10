# Source in the simulator shell only.
if [[ "$(cat /sys/module/nvidia/version)" != 580.178.04 ]]; then
    printf '%s\n' 'The isolated NVIDIA libraries require the loaded 580.178.04 module.' >&2
    return 1
fi
driver_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export LD_LIBRARY_PATH="$driver_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$driver_root/egl_nvidia.json"
