"""Attach metric semantic features to unchanged Gaussian rows, using bounded KNN."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial import cKDTree

from vslam.common import write_json, write_ply
from vslam.geometry.alignment import apply_similarity
from vslam.semantic.gaussian_io import read_gaussians
from vslam.semantic.schema import load_map, sha256, trajectory_hash


def interpolate_features(points, semantic, *, radius=0.08, sigma=0.04, k=8,
                         min_neighbors=1, min_observations=1, observation_cap=10,
                         min_coherence=0.2, chunk_size=1024):
    """Yield bounded-memory chunks; zero vectors remain explicitly invalid."""
    if not np.isfinite([radius, sigma, observation_cap, min_observations, min_coherence]).all():
        raise ValueError("Association parameters must be finite")
    if radius <= 0 or sigma <= 0 or k < 1 or not 1 <= min_neighbors <= k or min_observations < 1 or observation_cap < 1 or chunk_size < 1 or not 0 <= min_coherence <= 1:
        raise ValueError("Invalid association parameters")
    eligible = (semantic["observations"] >= min_observations) & (semantic["quality"] > 0)
    xyz = semantic["points"][eligible]
    if len(xyz) == 0:
        raise ValueError("No semantic voxels meet the observation/quality requirements")
    features = semantic["features"][eligible]
    counts, quality = semantic["observations"][eligible], semantic["quality"][eligible]
    tree = cKDTree(xyz)
    for start in range(0, len(points), chunk_size):
        batch = points[start:start + chunk_size]
        distance, index = tree.query(batch, k=list(range(1, k + 1)), distance_upper_bound=radius)
        present = np.isfinite(distance) & (index < len(xyz))
        safe = np.where(present, index, 0)
        # Shift log-weights per row: tiny sigma must not cause 0/0 underflow.
        log_weight = -0.5 * (distance / sigma) ** 2 + np.log(np.minimum(counts[safe], observation_cap) * quality[safe])
        log_weight[~present] = -np.inf
        offset = np.max(log_weight, axis=1, keepdims=True)
        offset[~np.isfinite(offset)] = 0
        weights = np.exp(log_weight - offset)
        sums = weights.sum(axis=1)
        weights /= np.maximum(sums[:, None], np.finfo(float).tiny)
        vector = np.einsum("bk,bkd->bd", weights, features[safe], optimize=True)
        coherence = np.linalg.norm(vector, axis=1)
        valid = (present.sum(1) >= min_neighbors) & (coherence >= min_coherence) & (coherence > 1e-8) & (sums > 0)
        vector[valid] /= coherence[valid, None]
        vector[~valid] = 0
        yield start, {
            "features": vector.astype(np.float32), "valid": valid,
            "neighbor_count": present.sum(1).astype(np.int32), "nearest_distance": distance[:, 0],
            "coherence": coherence, "observations": np.sum(weights * counts[safe], axis=1),
        }


def attach(gaussians, semantic_map, alignment, out, *, min_opacity=0.05, **options):
    if not np.isfinite(min_opacity) or not 0 <= min_opacity <= 1:
        raise ValueError("min_opacity must be in [0,1]")
    semantic = load_map(semantic_map)
    value = json.loads(Path(alignment).read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or value.get("convention") != "semantic_from_gaussian" or value.get("target_units") != "meters":
        raise ValueError("Unsupported alignment schema, direction or units")
    if str(semantic.get("units", "")) != "meters" or trajectory_hash(semantic) != value.get("trajectory_sha256"):
        raise ValueError("Semantic map and alignment must use the same final metric trajectory")
    _, geometry = read_gaussians(gaussians)
    points = geometry["points"]
    metric = apply_similarity(points, value["transform"])
    if not np.isfinite(metric).all():
        raise ValueError("Transformed Gaussian coordinates overflowed")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new/empty output directory to avoid mixing scene versions")
    out.mkdir(parents=True, exist_ok=True)
    n, d = len(points), semantic["features"].shape[1]
    features = open_memmap(out / "features.npy", mode="w+", dtype=np.float32, shape=(n, d))
    arrays = {name: np.zeros(n, dtype=dtype) for name, dtype in (
        ("valid", bool), ("neighbor_count", np.int32), ("nearest_distance", np.float64),
        ("coherence", np.float32), ("observations", np.float32))}
    for start, chunk in interpolate_features(metric, semantic, **options):
        stop = start + len(chunk["valid"])
        chunk["valid"] &= geometry["opacity"][start:stop] >= min_opacity
        chunk["features"][~chunk["valid"]] = 0
        features[start:stop] = chunk.pop("features")
        for name, data in chunk.items():
            arrays[name][start:stop] = data
    features.flush()
    del features
    np.savez_compressed(out / "geometry.npz", points=points, points_semantic=metric, colors=geometry["colors"], **arrays)
    valid = arrays["valid"]
    preview = geometry["colors"].copy()
    preview[~valid] = [80, 80, 80]
    write_ply(out / "coverage.ply", metric, preview)
    report = {
        "total_gaussians": n, "matched_gaussians": int(valid.sum()), "coverage": float(valid.mean()),
        "semantic_voxels": len(semantic["points"]), "feature_dimension": d,
        "feature_file_bytes": n * d * 4,
        "mean_nearest_distance_m": float(arrays["nearest_distance"][valid].mean()) if valid.any() else None,
        "mean_coherence": float(arrays["coherence"][valid].mean()) if valid.any() else None,
        "parameters": {"min_opacity": min_opacity, **options},
    }
    write_json(out / "report.json", report)
    # Manifest is written last: its absence means an incomplete scene, never queryable.
    write_json(out / "manifest.json", {
        "schema_version": 1, "kind": "semantic_gaussians", "clip_model": semantic["clip_model"],
        "gaussian_path": str(Path(gaussians).resolve()), "gaussian_sha256": sha256(gaussians),
        "gaussian_count": n, "semantic_map_sha256": sha256(semantic_map),
        "trajectory_sha256": trajectory_hash(semantic), "alignment": value,
        "features": "features.npy", "geometry": "geometry.npz",
        "points_frame": "gaussian_world", "points_semantic_frame": "trajectory_world_meters",
        "observations_definition": "distance/quality weighted mean of contributing voxel frame counts",
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--radius", type=float, default=0.08)
    parser.add_argument("--sigma", type=float, default=0.04)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--min-neighbors", type=int, default=1)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--observation-cap", type=float, default=10)
    parser.add_argument("--min-coherence", type=float, default=0.2)
    parser.add_argument("--min-opacity", type=float, default=0.05)
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = vars(parser.parse_args())
    args["semantic_map"] = args.pop("map")
    print(json.dumps(attach(**args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
