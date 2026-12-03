#!/usr/bin/env bash
# Run every real-data stage into a NEW directory; do not mix experiments.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
source scripts/env.sh
RUN=$(realpath -m "${1:?Usage: bash scripts/run_pipeline.sh NEW_OUTPUT_DIR [iterations=7000]}")
ITER=${2:-7000}
if [[ -e "$RUN" ]]; then echo "Use a new output directory: $RUN" >&2; exit 1; fi
python -c 'import torch, clip, segment_anything, diff_gaussian_rasterization, simple_knn._C; assert torch.cuda.is_available()'
test -f checkpoints/sam_vit_b_01ec64.pth
test -f checkpoints/clip/ViT-B-32.pt
test -x third_party/ORB_SLAM3/Examples/RGB-D/rgbd_tum
command -v colmap >/dev/null
mkdir -p "$RUN"
exec > >(tee "$RUN/pipeline.log") 2>&1
DATASET="$ROOT/data/raw/tum/rgbd_dataset_freiburg1_xyz"
ASSOC="$RUN/associations.txt"
TRAJECTORY="$RUN/orbslam3/CameraTrajectory.txt"
SCENE="$RUN/scene"
MODEL="$RUN/3dgs"
PLY="$MODEL/point_cloud/iteration_$ITER/point_cloud.ply"

bash scripts/download_data.sh
python -m vslam.data.association --root "$DATASET" --out "$ASSOC"
python -m vslam.cli.inspect_data --config configs/tum_fr1.yaml --out "$RUN/input"
python -m vslam.cli.match_pair --config configs/tum_fr1.yaml --out "$RUN/matches"
python -m vslam.cli.estimate_pair --input "$RUN/matches/pair.npz" --out "$RUN/geometry"
python -m vslam.optimization.ba --pair "$RUN/geometry/geometry.npz" --out "$RUN/ba"
python -m vslam.cli.run_vo --config configs/vo_rgbd.yaml --associations "$ASSOC" --max-frames 0 --out "$RUN/vo"
bash scripts/run_orbslam3.sh "$RUN/orbslam3" "$DATASET" "$ASSOC"
for item in vo orbslam3; do
  FILE="$RUN/$item/trajectory_tum.txt"
  if [[ "$item" == orbslam3 ]]; then FILE="$TRAJECTORY"; fi
  python -m vslam.evaluation.evaluate_trajectory --trajectory "$FILE" --groundtruth "$DATASET/groundtruth.txt" --out "$RUN/$item"
done
python -m vslam.reconstruction.select_frames --root "$DATASET" --out "$SCENE" --stride 10 --max-frames 80
bash scripts/run_colmap.sh "$SCENE" sfm
bash scripts/run_colmap.sh "$SCENE" undistort
bash scripts/train_3dgs.sh "$SCENE" "$MODEL" "$ITER"
python -m vslam.semantic.build_map --config configs/vo_rgbd.yaml --associations "$ASSOC" \
  --trajectory "$TRAJECTORY" --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --device cuda --max-frames 0 --frame-stride 15 --pixel-stride 8 \
  --clip-batch-size 16 --keep-models-on-device --save-previews --out "$RUN/semantic"
python -m vslam.cli.align_scene --colmap "$SCENE/sparse/0" --frames "$SCENE/frames.csv" \
  --trajectory "$TRAJECTORY" --mode sim3 --threshold 0.05 --out "$RUN/alignment.json"
python -m vslam.semantic.attach_gaussians --gaussians "$PLY" --map "$RUN/semantic/semantic_map.npz" \
  --alignment "$RUN/alignment.json" --out "$RUN/semantic_gaussians"
for TEXT in monitor keyboard chair; do
  QUERY="$RUN/query_$TEXT"
  python -m vslam.semantic.query --map "$RUN/semantic_gaussians" --text "$TEXT" \
    --alternatives monitor keyboard chair table wall floor book person --threshold 0.20 --margin 0.02 \
    --min-component-size 10 --export-gaussians --out "$QUERY"
  for VIEW in 0 3 7; do
    python -m vslam.semantic.render_query --gaussians "$PLY" --cameras "$MODEL/cameras.json" \
      --view-index "$VIEW" --out "$QUERY/original_$VIEW.png"
    python -m vslam.semantic.render_query --gaussians "$QUERY/highlighted.ply" --cameras "$MODEL/cameras.json" \
      --view-index "$VIEW" --out "$QUERY/highlight_$VIEW.png"
  done
done
python -m vslam.semantic.render_query --gaussians "$PLY" --cameras "$MODEL/cameras.json" \
  --all-views --out "$RUN/query_monitor/original_frames"
python -m vslam.semantic.render_query --gaussians "$RUN/query_monitor/highlighted.ply" --cameras "$MODEL/cameras.json" \
  --all-views --out "$RUN/query_monitor/highlight_frames"
python -m vslam.evaluation.report --run "$RUN" --iteration "$ITER"
uv pip freeze --python .venv/bin/python > "$RUN/environment.lock.txt"
echo "All real-data stages completed: $RUN"
