import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from vslam.common import backproject, make_K, nearest_pose, read_tum, transform, write_json, write_ply
from vslam.config import load_config
from vslam.data.association import read_associations
from vslam.cli.run_vo import load_rgbd
from vslam.semantic.schema import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--associations", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--clip-cache", default="checkpoints/clip")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-frames", type=int, default=1)
    parser.add_argument("--frame-stride", type=int, default=15)
    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--voxel-size", type=float, default=0.03)
    parser.add_argument("--clip-batch-size", type=int, default=16)
    parser.add_argument("--keep-models-on-device", action="store_true", help="Avoid per-frame model transfers when GPU memory permits")
    parser.add_argument("--save-previews", action="store_true", help="Save deterministic SAM region overlays")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.max_frames < 0 or min(args.frame_stride, args.pixel_stride, args.clip_batch_size) < 1 or not np.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("max-frames=0 表示全部；采样间隔、batch size 和体素大小必须大于零")

    import clip
    import torch
    from PIL import Image
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    cfg = load_config(args.config)
    root, out = Path(cfg["dataset"]["root"]), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("语义输出目录非空，请换一个目录以保留已有实验")
    out.mkdir(parents=True, exist_ok=True)
    K = make_K(cfg["camera"])

    # 当前实验假设 RGB 与深度已配准，并采用零畸变近似。
    if np.any(cfg["camera"]["distortion"]):
        raise ValueError("当前语义融合要求零畸变相机模型")

    times, poses = read_tum(args.trajectory)
    rows = read_associations(args.associations)[::args.frame_stride]
    if args.max_frames:
        rows = rows[:args.max_frames]

    # SAM 自动生成图像区域 mask；CLIP 为每个区域提取语义特征。
    sam = sam_model_registry["vit_b"](checkpoint=args.checkpoint).eval()
    mask_generator = SamAutomaticMaskGenerator(
        sam, points_per_side=16, points_per_batch=16, min_mask_region_area=0
    )
    model, preprocess = clip.load(
        "ViT-B/32", device="cpu", download_root=args.clip_cache
    )
    model.eval()
    if args.keep_models_on_device:
        sam.to(args.device)
        model.to(args.device)

    # 每个体素累计位置、颜色、CLIP 特征、总权重和观测次数。
    voxels = {}
    skipped_pose, frame_reports = 0, []

    started = time.perf_counter()
    for frame_index, row in enumerate(rows):
        frame_started = time.perf_counter()
        T_wc = nearest_pose(row[0], times, poses, tolerance=0.02)
        if T_wc is None:
            skipped_pose += 1
            continue

        bgr, depth = load_rgbd(root, row)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        expected = (cfg["camera"]["height"], cfg["camera"]["width"])
        if depth.shape != expected or rgb.shape[:2] != expected:
            raise ValueError("RGB/深度尺寸与相机配置不一致，不能直接反投影")

        # SAM 的 generate() 返回 mask、区域面积和 predicted_iou。
        sam.to(args.device)
        with torch.inference_mode():
            masks = mask_generator.generate(rgb)
        if not args.keep_models_on_device:
            sam.cpu()

        # 去掉过小或几乎覆盖整张图的区域，小区域优先分配重叠像素。
        masks = sorted(
            [m for m in masks if 200 <= m["area"] <= 0.8 * rgb.shape[0] * rgb.shape[1]],
            key=lambda m: m["area"]
        )[:50]
        labels = np.full(depth.shape, -1, dtype=np.int32)
        features, weights, crops = [], [], []

        model.to(args.device)
        for region_id, mask in enumerate(masks):
            seg = mask["segmentation"]
            yy, xx = np.where(seg)
            x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
            crop = rgb[y0:y1, x0:x1].copy()
            crop[~seg[y0:y1, x0:x1]] = 127

            # preprocess 把 PIL 图片转成 CLIP 所需的张量；encode_image 提取图像特征。
            crops.append(preprocess(Image.fromarray(crop)))
            weights.append(float(np.clip(mask["predicted_iou"], 0.05, 1.0)))
            labels[seg & (labels < 0)] = region_id

        for start in range(0, len(crops), args.clip_batch_size):
            image = torch.stack(crops[start:start + args.clip_batch_size]).to(args.device)
            with torch.inference_mode():
                feature = model.encode_image(image).float()
                feature /= feature.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            features.extend(feature.cpu().numpy())

        if not args.keep_models_on_device:
            model.cpu()
        if not features:
            continue

        features = np.asarray(features, dtype=np.float32)
        if args.save_previews:
            preview = rgb.copy()
            palette = np.random.default_rng(0).integers(30, 240, (len(features), 3))
            covered = labels >= 0
            preview[covered] = (0.55 * rgb[covered] + 0.45 * palette[labels[covered]]).astype(np.uint8)
            preview_dir = out / "previews"
            preview_dir.mkdir(exist_ok=True)
            Image.fromarray(preview).save(preview_dir / f"sam_{frame_index:04d}.png")

        # 每隔 pixel_stride 个像素采样一次，降低反投影计算量。
        yy, xx = np.mgrid[
            0:cfg["camera"]["height"]:args.pixel_stride,
            0:cfg["camera"]["width"]:args.pixel_stride
        ]
        xx, yy = xx.ravel(), yy.ravel()
        z = depth[yy, xx].astype(float) / cfg["camera"]["depth_scale"]
        region_ids = labels[yy, xx]

        valid = (
            (z >= cfg["vo"]["min_depth"])
            & (z <= cfg["vo"]["max_depth"])
            & (region_ids >= 0)
        )
        xx, yy, z, region_ids = xx[valid], yy[valid], z[valid], region_ids[valid]

        # 先反投影到相机坐标，再用 T_wc 转到世界坐标。
        points = transform(T_wc, backproject(np.column_stack([xx, yy]), z, K))
        voxel_ids = np.floor(points / args.voxel_size).astype(int)

        # 同一帧同一体素只累计一次，避免重复像素提高该帧权重。
        seen = set()
        for voxel_id, point, color, rid in zip(voxel_ids, points, rgb[yy, xx], region_ids):
            key = tuple(voxel_id)
            if key in seen:
                continue
            seen.add(key)

            if key not in voxels:
                voxels[key] = [
                    np.zeros(3), np.zeros(3), np.zeros(features.shape[1]), 0.0, 0
                ]
            item = voxels[key]
            weight = weights[rid]
            item[0] += weight * point
            item[1] += weight * color
            item[2] += weight * features[rid]
            item[3] += weight
            item[4] += 1

        frame_reports.append({
            "timestamp": row[0],
            "rgb_path": row[1],
            "regions": len(features),
            "sampled_points": len(points),
            "elapsed_s": time.perf_counter() - frame_started,
        })
        print(f"Frame {frame_index + 1}/{len(rows)}: {len(features)} regions, {len(points)} samples, {len(voxels)} voxels", flush=True)

    # 对每个体素的累计值求加权平均，得到语义点云。
    if not voxels:
        raise RuntimeError("没有有效语义点，请检查深度、姿态和 SAM mask")
    values = list(voxels.values())
    points = np.array([v[0] / v[3] for v in values])
    colors = np.array([v[1] / v[3] for v in values]).astype(np.uint8)
    features = np.array([v[2] / v[3] for v in values], dtype=np.float32)
    observations = np.array([v[4] for v in values], dtype=np.int32)
    quality = np.array([v[3] / v[4] for v in values], dtype=np.float32)
    norms = np.linalg.norm(features, axis=1)
    valid = np.isfinite(features).all(axis=1) & (norms > 1e-8)
    points, colors, observations, quality = points[valid], colors[valid], observations[valid], quality[valid]
    features = features[valid] / norms[valid, None]
    if not len(points):
        raise RuntimeError("CLIP 特征全部无效或相互抵消")

    np.savez_compressed(
        out / "semantic_map.npz",
        points=points, colors=colors, features=features,
        observations=observations, quality=quality, clip_model="ViT-B/32",
        trajectory=str(Path(args.trajectory).resolve()),
        trajectory_sha256=sha256(args.trajectory), coordinate_frame="trajectory_world",
        schema_version=2, config_sha256=sha256(args.config), associations_sha256=sha256(args.associations),
        voxel_size=args.voxel_size, units="meters"
    )
    write_ply(out / "semantic_map.ply", points, colors)
    write_json(out / "report.json", {
        "fused_frames": len(frame_reports),
        "skipped_missing_pose": skipped_pose,
        "voxels": len(points),
        "requested_frames": len(rows),
        "elapsed_s": time.perf_counter() - started,
        "device": args.device,
        "clip_batch_size": args.clip_batch_size,
        "keep_models_on_device": args.keep_models_on_device,
        "checkpoint_sha256": sha256(args.checkpoint),
        "frame_reports": frame_reports
    })


if __name__ == "__main__":
    main()
