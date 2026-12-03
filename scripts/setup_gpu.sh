#!/usr/bin/env bash
# Ubuntu host with CUDA 11.8, GCC 11 and existing third_party checkouts.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then uv venv --python python3 .venv; fi
source scripts/env.sh
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/.local/uv-cache}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
uv pip install --python .venv/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv/bin/python -r requirements-models.txt -e .
uv pip install --python .venv/bin/python --no-build-isolation -e third_party/CLIP -e third_party/segment-anything
uv pip install --python .venv/bin/python --no-build-isolation \
  third_party/gaussian-splatting/submodules/diff-gaussian-rasterization \
  third_party/gaussian-splatting/submodules/simple-knn
python - <<'PY'
import torch
import clip
import segment_anything
import diff_gaussian_rasterization
import simple_knn._C
assert torch.cuda.is_available(), 'CUDA device access is required'
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
mkdir -p outputs/setup
uv pip freeze --python .venv/bin/python > outputs/setup/environment.lock.txt
