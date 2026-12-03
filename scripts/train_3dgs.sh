#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/scripts/env.sh"
SCENE=$(realpath "${1:?传入 COLMAP 场景目录}")
OUT=$(realpath -m "${2:?传入新的模型输出目录}")
ITER=${3:-3000}
if ! [[ "$ITER" =~ ^[1-9][0-9]*$ ]]; then echo 'iterations must be a positive integer' >&2; exit 1; fi
if [[ -d "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]]; then
  echo "Use a new/empty model directory: $OUT" >&2
  exit 1
fi
DENSIFY_UNTIL=${DENSIFY_UNTIL:-$(( ITER / 2 ))}
if (( DENSIFY_UNTIL > 15000 )); then DENSIFY_UNTIL=15000; fi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable: run nvidia-smi and check device access"'

cd "$ROOT/third_party/gaussian-splatting"

# -s 指定 COLMAP 场景；-m 指定模型输出目录。
# --eval 启用训练/测试图像划分，-r 2 将输入分辨率缩小一半。
# --data_device cpu 节省显存，但模型训练仍在 GPU 上执行。
python train.py \
  -s "$SCENE" -m "$OUT" \
  --eval -r 2 \
  --data_device cpu \
  --iterations "$ITER" \
  --densify_until_iter "$DENSIFY_UNTIL" \
  --disable_viewer \
  --test_iterations 3000 "$ITER" \
  --save_iterations 3000 "$ITER" \
  --checkpoint_iterations "$ITER"

# 渲染测试视角，并计算 PSNR、SSIM、LPIPS 等指标。
python render.py -m "$OUT" --iteration "$ITER"
python metrics.py -m "$OUT"
# Upstream metrics.py catches exceptions; verify that it actually produced metrics.
python - "$OUT/results.json" "$ITER" <<'PY'
import json
import sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())[f"ours_{sys.argv[2]}"]
assert all(key in result for key in ("PSNR", "SSIM", "LPIPS")), result
print(result)
PY
