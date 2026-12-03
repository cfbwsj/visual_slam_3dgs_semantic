#!/usr/bin/env bash
# Source this file from any directory to activate the project runtime.
VSLAM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$VSLAM_ROOT/.venv/bin/activate"
export PATH="$VSLAM_ROOT/.local/usr/bin:$VSLAM_ROOT/.local/bin:$PATH"
export LD_LIBRARY_PATH="$VSLAM_ROOT/.local/usr/lib/x86_64-linux-gnu:$VSLAM_ROOT/.local/lib:$VSLAM_ROOT/.local/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export PATH="$CUDA_HOME/bin:$PATH"
export CC=${CC:-gcc-11} CXX=${CXX:-g++-11}
export BUILD_JOBS=${BUILD_JOBS:-4}
if ! [[ "$BUILD_JOBS" =~ ^[1-8]$ ]]; then
  echo 'BUILD_JOBS must be an integer from 1 to 8' >&2
  return 1
fi
export MAX_JOBS="$BUILD_JOBS"
export OMP_NUM_THREADS="$BUILD_JOBS" OPENBLAS_NUM_THREADS="$BUILD_JOBS" MKL_NUM_THREADS="$BUILD_JOBS"
export MPLCONFIGDIR="$VSLAM_ROOT/.local/matplotlib"
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-offscreen}
export TORCH_HOME="$VSLAM_ROOT/checkpoints/torch"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$VSLAM_ROOT/.local/uv-cache}
