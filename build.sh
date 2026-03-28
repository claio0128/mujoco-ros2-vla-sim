#!/usr/bin/env bash
# build.sh — compile all ROS2 packages
set -euo pipefail

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate ros2_humble

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="$CONDA_PREFIX/bin/python3"
INC="$CONDA_PREFIX/include/python3.11"
LIB="$CONDA_PREFIX/lib/libpython3.11.dylib"
NP_INC="$CONDA_PREFIX/lib/python3.11/site-packages/numpy/_core/include"

CMAKE_ARGS=(
  -DPython_EXECUTABLE="$PY"
  -DPython_ROOT_DIR="$CONDA_PREFIX"
  -DPython_INCLUDE_DIR="$INC"
  -DPython_LIBRARY="$LIB"
  -DPython_NumPy_INCLUDE_DIR="$NP_INC"
)

KMP_DUPLICATE_LIB_OK=TRUE colcon build \
  --cmake-args "${CMAKE_ARGS[@]}" \
  "$@"

echo ""
echo "Build complete. Run ./launch.sh to start the simulator."
