#!/usr/bin/env bash
# setup.sh — one-time environment setup for mujoco-ros2-vla-sim
# Run once after cloning. Requires Miniforge3 with RoboStack ros2_humble env.
# See README for Miniforge/RoboStack install instructions.
set -euo pipefail

CONDA_SCRIPT="$HOME/miniforge3/etc/profile.d/conda.sh"
if [ ! -f "$CONDA_SCRIPT" ]; then
  echo "ERROR: Miniforge not found at ~/miniforge3. Install from https://github.com/conda-forge/miniforge"
  exit 1
fi
source "$CONDA_SCRIPT"

# Create env if it doesn't exist
if ! conda env list | grep -q "ros2_humble"; then
  echo "Creating ros2_humble conda environment..."
  mamba create -n ros2_humble \
    -c robostack-humble -c conda-forge \
    ros-humble-desktop python=3.11 compilers cmake pkg-config \
    ros-humble-cv-bridge ros-humble-vision-opencv \
    colcon-common-extensions catkin_tools \
    mujoco numpy scipy pillow opencv \
    -y
fi

conda activate ros2_humble

# Python deps
pip install \
  "transformers>=4.40,<5" \
  "timm>=0.9.10,<1.0.0" \
  "numpy==2.3.5" \
  pin-pink \
  ikpy \
  huggingface_hub

# cmake downgrade (needed for rosidl_generator_py compatibility)
mamba install -y "cmake<4" 2>/dev/null || true

# numpy/core symlink for cv_bridge compat
NUMPY_CORE="$CONDA_PREFIX/lib/python3.11/site-packages/numpy/core"
NUMPY_NEW="$CONDA_PREFIX/lib/python3.11/site-packages/numpy/_core"
if [ -d "$NUMPY_NEW" ] && [ ! -L "$NUMPY_CORE/include" ]; then
  ln -sf "$NUMPY_NEW/include" "$NUMPY_CORE/include" 2>/dev/null || true
fi

echo ""
echo "Environment ready. Run ./build.sh to compile ROS2 packages."
