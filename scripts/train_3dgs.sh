#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SCENE=$(realpath "${1:?传入 COLMAP 场景目录}")
OUT=$(realpath -m "${2:?传入新的模型输出目录}")
ITER=${3:-3000}

cd "$ROOT/third_party/gaussian-splatting"

# -s 指定 COLMAP 场景；-m 指定模型输出目录。
# --eval 启用训练/测试图像划分，-r 2 将输入分辨率缩小一半。
# --data_device cpu 节省显存，但模型训练仍在 GPU 上执行。
python train.py \
  -s "$SCENE" -m "$OUT" \
  --eval -r 2 \
  --data_device cpu \
  --iterations "$ITER" \
  --densify_until_iter 1500 \
  --test_iterations "$ITER" \
  --save_iterations "$ITER"

# 渲染测试视角，并计算 PSNR、SSIM、LPIPS 等指标。
python render.py -m "$OUT" --iteration "$ITER"
python metrics.py -m "$OUT"