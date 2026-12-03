#!/usr/bin/env bash
set -euo pipefail

# 从脚本所在位置推导项目根目录，避免依赖当前终端目录。
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX="$ROOT/.local"
JOBS=${BUILD_JOBS:-2}
if ! [[ "$JOBS" =~ ^[1-8]$ ]]; then
  echo 'BUILD_JOBS must be an integer from 1 to 8' >&2
  exit 1
fi
export CMAKE_PREFIX_PATH="$PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
# Eigen allocation/deallocation ABI must agree across ORB and g2o. GCC's
# default C++17 uses aligned new, whereas upstream ORB explicitly uses C++11.
CXX_OPTIONS=(-DCMAKE_CXX_STANDARD=14 -DCMAKE_CXX_STANDARD_REQUIRED=ON)
ORB="$ROOT/third_party/ORB_SLAM3"
PATCH="$ROOT/scripts/patches/orbslam3-headless.patch"
if ! git -C "$ORB" apply --reverse --check "$PATCH" 2>/dev/null; then
  git -C "$ORB" apply --check "$PATCH"
  git -C "$ORB" apply "$PATCH"
fi

# 先编译并安装 Pangolin，ORB-SLAM3 的可视化窗口会用到它。
cmake -S "$ROOT/third_party/Pangolin" -B "$ROOT/third_party/Pangolin/build" \
  "${CXX_OPTIONS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DBUILD_PANGOLIN_PYTHON=OFF \
  -DBUILD_PANGOLIN_FFMPEG=OFF \
  -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF
# TUM 图像由 OpenCV 读取，无需 Pangolin 的旧 FFmpeg 视频接口。
cmake --build "$ROOT/third_party/Pangolin/build" -j"$JOBS"
cmake --install "$ROOT/third_party/Pangolin/build"

# 编译 ORB-SLAM3 仓库自带的 DBoW2、g2o 和 Sophus。
ORB="$ROOT/third_party/ORB_SLAM3"
for library in DBoW2 g2o Sophus; do
  EXTRA_OPTIONS=()
  if [[ "$library" == Sophus ]]; then
    EXTRA_OPTIONS=(-DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF)
  fi
  cmake -S "$ORB/Thirdparty/$library" -B "$ORB/Thirdparty/$library/build" \
    -DCMAKE_BUILD_TYPE=Release "${CXX_OPTIONS[@]}" "${EXTRA_OPTIONS[@]}"
  cmake --build "$ORB/Thirdparty/$library/build" -j"$JOBS"
done

# 首次运行时解压 ORB 词袋文件；后续运行不需要重复解压。
if [[ ! -f "$ORB/Vocabulary/ORBvoc.txt" ]]; then
  tar -xf "$ORB/Vocabulary/ORBvoc.txt.tar.gz" -C "$ORB/Vocabulary"
fi

# 最后编译 ORB-SLAM3 主程序和 RGB-D 示例。
cmake -S "$ORB" -B "$ORB/build" -DCMAKE_BUILD_TYPE=Release "${CXX_OPTIONS[@]}"
cmake --build "$ORB/build" --target rgbd_tum -j"$JOBS"
