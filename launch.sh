#!/usr/bin/env bash
# launch.sh — activate env and start the full simulator
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate ros2_humble
source "$SCRIPT_DIR/install/setup.bash" 2>/dev/null || {
  echo "ERROR: install/ not found. Run ./build.sh first."
  exit 1
}

export KMP_DUPLICATE_LIB_OK=TRUE
# Allow MPS to use full unified memory (Apple Silicon)
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

echo "Starting mujoco-ros2-vla-sim..."
exec ros2 launch sim_bringup sim.launch.py "$@"
