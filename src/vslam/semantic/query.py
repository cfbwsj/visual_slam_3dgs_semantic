"""Text retrieval for semantic points or semantic Gaussians, with metric localization."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from vslam.common import write_json, write_ply
from vslam.semantic.schema import load_map, sha256


def score_features(features, text_features, valid, counts, threshold=0.2, min_observations=1, margin=0.0, chunk_size=4096):
    text_features = np.asarray(text_features, dtype=np.float32)
    if text_features.ndim != 2 or text_features.shape[1] != features.shape[1] or len(text_features) < 1:
        raise ValueError("Text and image feature dimensions differ or no query candidates supplied")
    norms = np.linalg.norm(text_features, axis=1)
    if not np.isfinite(text_features).all() or (norms < 1e-8).any():
        raise ValueError("Text features must be finite and nonzero")
    if not np.isfinite([threshold, min_observations, margin]).all() or not -1 <= threshold <= 1 or min_observations < 1 or margin < 0 or chunk_size < 1:
        raise ValueError("Invalid retrieval threshold, margin or observations")
    text_features = text_features / norms[:, None]
    scores = np.zeros((len(features), len(text_features)), np.float32)
    selected = np.zeros(len(features), bool)
    for start in range(0, len(features), chunk_size):
        stop = min(start + chunk_size, len(features))
        vectors = np.asarray(features[start:stop])
        norm = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite scene features")
        values = (vectors / np.maximum(norm[:, None], 1e-8)) @ text_features.T
        scores[start:stop] = np.clip(values, -1, 1)
        good = np.asarray(valid[start:stop]) & (norm > 1e-8) & (counts[start:stop] >= min_observations) & (values[:, 0] >= threshold)
        if len(text_features) > 1:
            # Ties do not count as positive identification.
            good &= values[:, 0] - values[:, 1:].max(axis=1) > margin
        selected[start:stop] = good
    return scores, selected


def localize(points, selected, voxel_size=0.1, min_component_size=1, original_points=None):
    if not np.isfinite(voxel_size) or voxel_size <= 0 or min_component_size < 1:
        raise ValueError("Invalid component voxel size or minimum size")
    indices = np.flatnonzero(selected)
    cells = np.floor(points[indices] / voxel_size).astype(np.int64)
    buckets = {}
    for index, cell in zip(indices, cells):
        buckets.setdefault(tuple(cell), []).append(int(index))
    remaining, components = set(buckets), []
    offsets = list(product((-1, 0, 1), repeat=3))
    # 26-connected occupied voxels: memory linear in selected Gaussians, no dense distance matrix.
    for first in sorted(buckets):
        if first not in remaining:
            continue
        remaining.remove(first)
        queue, component = [first], []
        while queue:
            current = queue.pop()
            component.extend(buckets[current])
            for offset in offsets:
                other = tuple(a + b for a, b in zip(current, offset))
                if other in remaining:
                    remaining.remove(other)
                    queue.append(other)
        if len(component) >= min_component_size:
            components.append(np.array(component))
    components.sort(key=lambda c: (-len(c), int(c.min())))
    kept, reports = np.zeros(len(points), bool), []
    for number, index in enumerate(components):
        kept[index] = True
        p = points[index]
        result = {"id": number, "count": len(index), "centroid_m": p.mean(0).tolist(),
                  "bbox_min_m": p.min(0).tolist(), "bbox_max_m": p.max(0).tolist()}
        if original_points is not None:
            g = original_points[index]
            result.update(centroid_gaussian=g.mean(0).tolist(), bbox_min_gaussian=g.min(0).tolist(), bbox_max_gaussian=g.max(0).tolist())
        reports.append(result)
    return kept, reports


def load_scene(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "semantic_gaussians":
        raise ValueError("Unsupported semantic Gaussian scene format")
    features = np.load(path / "features.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "geometry.npz", allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    n = manifest["gaussian_count"]
    if features.ndim != 2 or features.shape[0] != n or features.shape[1] < 1:
        raise ValueError("Scene feature count mismatch")
    for name in ("points", "points_semantic"):
        if data[name].shape != (n, 3) or not np.isfinite(data[name]).all():
            raise ValueError(f"Invalid scene {name}")
    for name in ("valid", "observations"):
        if data[name].shape != (n,) or not np.isfinite(data[name]).all():
            raise ValueError(f"Invalid scene {name}")
    data["features"], data["clip_model"] = features, manifest["clip_model"]
    return data, manifest


def encode_text(names, model_name, cache, precomputed=None):
    if precomputed:
        with np.load(precomputed, allow_pickle=False) as f:
            if str(f["clip_model"].item()) != model_name or f["names"].tolist() != names:
                raise ValueError("Precomputed text model/names must exactly match the scene and ordered query candidates")
            return f["features"].copy()
    if model_name.startswith("synthetic"):
        raise ValueError("Synthetic features require --text-features; they are not CLIP embeddings")
    import clip
    import torch

    model, _ = clip.load(model_name, device="cpu", download_root=cache)
    model.eval()
    with torch.inference_mode():
        return model.encode_text(clip.tokenize([f"a photo of a {name}" for name in names])).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="semantic_map.npz or semantic Gaussian directory")
    parser.add_argument("--text", default="chair")
    parser.add_argument("--alternatives", nargs="*", default=["table", "wall", "floor", "monitor"])
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--min-observations", type=float, default=1)
    parser.add_argument("--cluster-voxel-size", type=float, default=0.1, help="26-connected cell width, in semantic meters")
    parser.add_argument("--min-component-size", type=int, default=1)
    parser.add_argument("--clip-cache", default="checkpoints/clip")
    parser.add_argument("--text-features", help="Offline NPZ: features, names, clip_model; also supports synthetic tests")
    parser.add_argument("--export-gaussians", action="store_true", help="Write a renderable highlighted.ply, retaining all Gaussian fields")
    parser.add_argument("--gaussians", help="Optional relocated source PLY; its hash must match manifest")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if Path(args.map).is_dir():
        data, manifest = load_scene(args.map)
        metric = data["points_semantic"]
        valid = data["valid"]
    else:
        data, manifest = load_map(args.map), None
        metric, valid = data["points"], np.ones(len(data["points"]), bool)
        if str(data.get("units", "")) != "meters":
            raise ValueError("Localization requires a map with units=meters")
    if args.export_gaussians and manifest is None:
        parser.error("--export-gaussians requires an attached Gaussian scene directory")
    source = None
    if args.export_gaussians:
        source = args.gaussians or manifest["gaussian_path"]
        if sha256(source) != manifest["gaussian_sha256"]:
            raise ValueError("Gaussian file changed since association; reattach features (row order may differ)")
    names = list(dict.fromkeys([args.text] + args.alternatives))
    text_features = encode_text(names, data["clip_model"], args.clip_cache, args.text_features)
    scores, selected = score_features(data["features"], text_features, valid, data["observations"], args.threshold, args.min_observations, args.margin)
    raw_count = int(selected.sum())
    selected, objects = localize(metric, selected, args.cluster_voxel_size, args.min_component_size, data["points"] if manifest else None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    colors = np.full((len(metric), 3), 100, dtype=np.uint8)
    colors[selected] = [255, 60, 30]
    write_ply(out / "query.ply", metric, colors)
    write_ply(out / "selected.ply", metric[selected], colors[selected])
    np.savez_compressed(out / "scores.npz", scores=scores, selected=selected, valid=valid, names=np.array(names),
                        gaussian_sha256=manifest["gaussian_sha256"] if manifest else "")
    if source:
        from vslam.semantic.gaussian_io import highlight_gaussians
        highlight_gaussians(source, out / "highlighted.ply", selected)
    write_json(out / "report.json", {
        "query": args.text, "selected_points": int(selected.sum()), "raw_selected_points": raw_count,
        "total_points": len(metric), "valid_points": int(np.sum(valid)), "threshold": args.threshold,
        "margin": args.margin, "candidates": names, "clip_model": data["clip_model"],
        "min_observations": args.min_observations, "min_component_size": args.min_component_size,
        "cluster_voxel_size_m": args.cluster_voxel_size, "coordinate_frame": "trajectory_world_meters",
        "score_type": "cosine similarity, not calibrated probability", "objects": objects,
        "gaussian_sha256": manifest["gaussian_sha256"] if manifest else None,
    })
    print(f"Selected {selected.sum()}/{len(metric)} points in {len(objects)} spatial components")


if __name__ == "__main__":
    main()
