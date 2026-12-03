#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/scripts/env.sh"

SCENE=$(realpath "${1:?用法: bash scripts/run_colmap.sh 场景目录 sfm或undistort [模型编号]}")
MODE=${2:-sfm}
MODEL=${3:-0}

# sfm：提取特征、匹配并重建稀疏模型。
if [[ "$MODE" == "sfm" ]]; then
  mkdir -p "$SCENE/distorted/sparse"

  # 这里关闭 SIFT GPU，先用 CPU 跑通流程。
  colmap feature_extractor \
    --database_path "$SCENE/distorted/database.db" \
    --image_path "$SCENE/input" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV \
    --SiftExtraction.num_threads "$BUILD_JOBS" \
    --SiftExtraction.use_gpu 0

  colmap exhaustive_matcher \
    --database_path "$SCENE/distorted/database.db" \
    --SiftMatching.num_threads "$BUILD_JOBS" \
    --SiftMatching.use_gpu 0

  colmap mapper \
    --database_path "$SCENE/distorted/database.db" \
    --image_path "$SCENE/input" \
    --Mapper.num_threads "$BUILD_JOBS" \
    --output_path "$SCENE/distorted/sparse"

  echo "SfM 完成。先检查 sparse 下的模型，再执行 undistort。"

# undistort：选择一个稀疏模型，生成去畸变图片和 3DGS 所需目录。
elif [[ "$MODE" == "undistort" ]]; then
  colmap model_analyzer --path "$SCENE/distorted/sparse/$MODEL"

  colmap image_undistorter \
    --image_path "$SCENE/input" \
    --input_path "$SCENE/distorted/sparse/$MODEL" \
    --output_path "$SCENE" \
    --output_type COLMAP

  # 3DGS 默认从 sparse/0 读取相机、图像和稀疏点文件。
  mkdir -p "$SCENE/sparse/0"
  for name in cameras images points3D; do
    cp "$SCENE/sparse/$name.bin" "$SCENE/sparse/0/$name.bin"
  done
else
  echo "MODE 必须是 sfm 或 undistort"
  exit 1
fi
