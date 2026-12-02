"""Deterministic CPU integration demo; synthetic vectors are NOT CLIP quality evidence."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from vslam.common import make_T, write_json, write_tum
from vslam.geometry.alignment import apply_similarity, inverse_similarity
from vslam.semantic.schema import sha256


def create_fixture(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    truth = {"scale": 1.7, "rotation": Rotation.from_rotvec([0.1, -0.2, 0.15]).as_matrix().tolist(), "translation": [0.6, -0.4, 1.0]}
    centers = np.array([[0., 0., 2.], [0.7, 0., 2.], [0., 0.7, 2.]])
    labels = np.repeat(np.arange(3), 60)
    source_points = centers[labels] + rng.normal(0, 0.012, (180, 3))
    source_points = np.vstack([source_points, rng.uniform([3, 3, 3], [4, 4, 4], (10, 3))])
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(9)]
    fields += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    vertices = np.zeros(190, dtype=[(name, "<f4") for name in fields] + [("stable_id", "<i4")])
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = source_points[:, i]
        vertices[f"scale_{i}"] = np.log(0.01)
        vertices[f"f_dc_{i}"] = rng.normal(0, 0.2, 190)
    for i in range(9):
        vertices[f"f_rest_{i}"] = rng.normal(0, 0.02, 190)
    vertices["rot_0"] = 1
    vertices["opacity"] = 3
    vertices["opacity"][:3] = -12  # These Gaussians must not receive queryable semantics.
    vertices["stable_id"] = np.arange(190)
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(out / "gaussians.ply")

    cameras = rng.uniform([-1, -0.8, -0.2], [1, 0.8, 0.5], (16, 3))
    cameras[0] = 0
    target_cameras = apply_similarity(cameras, truth)
    target_cameras[-2:] += [1., -1., 0.8]  # Deliberately incorrect correspondences.
    times = 100 + np.arange(16) * 0.1
    write_tum(out / "trajectory.txt", times, [make_T(np.eye(3), c) for c in target_cameras])
    (out / "colmap").mkdir(exist_ok=True)
    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "timestamp", "original", "sharpness"])
        for i, timestamp in enumerate(times):
            writer.writerow([f"{i:06d}.png", timestamp, f"rgb/{timestamp:.3f}.png", 100])
    with (out / "colmap/images.txt").open("w", encoding="utf-8") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for i, c in enumerate(cameras):
            f.write(f"{i+1} 1 0 0 0 {-c[0]} {-c[1]} {-c[2]} 1 {i:06d}.png\n\n")
    write_json(out / "cameras.json", [dict(id=i, img_name=f"{i:06d}", width=640, height=480, fx=500, fy=500,
                                          position=c.tolist(), rotation=np.eye(3).tolist()) for i, c in enumerate(cameras)])
    np.savez_compressed(out / "semantic_map.npz", points=apply_similarity(source_points[:180], truth),
                        colors=np.full((180, 3), 120, np.uint8), features=np.eye(3, dtype=np.float32)[labels],
                        observations=np.full(180, 3), quality=np.full(180, 0.9), units="meters", clip_model="synthetic-3d",
                        trajectory_sha256=sha256(out / "trajectory.txt"), schema_version=2)
    np.savez_compressed(out / "text_features.npz", names=np.array(["chair", "table", "wall"]), features=np.eye(3), clip_model="synthetic-3d")
    write_json(out / "truth.json", {"transform": truth, "expected_matched": 177, "expected_chair": 57})
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Use an empty demo output directory")
    truth = create_fixture(out)

    def run(module, *arguments):
        subprocess.run([sys.executable, "-m", module, *map(str, arguments)], check=True)

    run("vslam.cli.align_scene", "--colmap", out / "colmap", "--frames", out / "frames.csv",
        "--trajectory", out / "trajectory.txt", "--out", out / "alignment.json")
    run("vslam.semantic.attach_gaussians", "--gaussians", out / "gaussians.ply", "--map", out / "semantic_map.npz",
        "--alignment", out / "alignment.json", "--out", out / "scene", "--chunk-size", 17)
    run("vslam.semantic.query", "--map", out / "scene", "--text", "chair", "--alternatives", "table", "wall",
        "--text-features", out / "text_features.npz", "--threshold", 0.5, "--export-gaussians", "--out", out / "query")
    alignment = json.loads((out / "alignment.json").read_text())
    association = json.loads((out / "scene/report.json").read_text())
    query = json.loads((out / "query/report.json").read_text())
    with np.load(out / "query/scores.npz") as data:
        selected = data["selected"]
    expected = np.zeros(190, bool)
    expected[3:60] = True
    recovered = apply_similarity(apply_similarity(np.eye(3), truth), inverse_similarity(alignment["transform"]))
    errors = float(np.max(np.abs(recovered - np.eye(3))))
    if not (alignment["report"]["inliers"] == 14 and association["matched_gaussians"] == 177 and
            np.array_equal(selected, expected) and errors < 1e-6 and len(query["objects"]) == 1):
        raise RuntimeError("Synthetic pipeline failed its known-ground-truth checks")
    write_json(out / "validation.json", {
        "passed": True, "data": "synthetic geometry and embeddings; not real CLIP evaluation",
        "alignment_inliers": 14, "alignment_transform_max_error": errors,
        "matched_gaussians": 177, "total_gaussians": 190, "selected_chair": 57,
        "query_precision": 1.0, "query_recall": 1.0,
    })
    print(f"Synthetic end-to-end checks passed: {out / 'validation.json'}")


if __name__ == "__main__":
    main()
