"""Match COLMAP camera names to TUM timestamps and estimate a world transform."""
import argparse
import csv
from pathlib import Path

import numpy as np

from vslam.common import read_tum, write_json
from vslam.geometry.alignment import robust_align
from vslam.reconstruction.colmap import read_images
from vslam.semantic.schema import sha256


def camera_pairs(colmap, frames, trajectory, tolerance=0.02):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("timestamp tolerance must be positive")
    images, model_file = read_images(colmap)
    with Path(frames).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_name = {row["name"]: float(row["timestamp"]) for row in rows}
    if len(by_name) != len(rows) or not np.isfinite(list(by_name.values())).all():
        raise ValueError("frames.csv contains duplicate names or invalid timestamps")
    times, poses = read_tum(trajectory)
    if len(times) == 0 or not np.isfinite(times).all() or not np.isfinite(poses).all() or np.any(np.diff(times) <= 0):
        raise ValueError("TUM timestamps must be finite and strictly increasing")
    candidates, missing = [], []
    for image in images:
        name = image["name"]
        if name not in by_name:
            missing.append(name)
            continue
        dt = np.abs(times - by_name[name])
        i = int(dt.argmin())
        if dt[i] <= tolerance:
            candidates.append((float(dt[i]), name, i, image["center"]))
        else:
            missing.append(name)
    # Each trajectory sample contributes at most once; do not reuse one pose for many images.
    source, target, matches, used = [], [], [], set()
    for dt, name, i, center in sorted(candidates, key=lambda row: (row[0], row[1])):
        if i in used:
            missing.append(name)
            continue
        used.add(i)
        source.append(center)
        target.append(poses[i, :3, 3])
        matches.append({"name": name, "timestamp": by_name[name], "pose_timestamp": float(times[i]), "dt": dt})
    return np.asarray(source).reshape(-1, 3), np.asarray(target).reshape(-1, 3), {
        "colmap_images": str(model_file.resolve()), "colmap_images_sha256": sha256(model_file),
        "frames_sha256": sha256(frames), "matches": matches, "unmatched_names": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--colmap", help="Directory containing images.bin or images.txt")
    group.add_argument("--pairs", help="NPZ with source[N,3], target[N,3]; target uses the given trajectory world")
    parser.add_argument("--frames", help="Stage 5 frames.csv, required with --colmap")
    parser.add_argument("--trajectory", required=True, help="Same final TUM T_wc file used by semantic build_map")
    parser.add_argument("--mode", choices=["se3", "sim3"], default="sim3")
    parser.add_argument("--timestamp-tolerance", type=float, default=0.02)
    parser.add_argument("--threshold", type=float, default=0.05, help="RANSAC distance in semantic meters")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--min-inliers", type=int, default=6)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not 0 < args.min_inlier_ratio <= 1:
        parser.error("--min-inlier-ratio must be in (0,1]")
    if args.colmap:
        if not args.frames:
            parser.error("--frames is required with --colmap")
        source, target, provenance = camera_pairs(args.colmap, args.frames, args.trajectory, args.timestamp_tolerance)
    else:
        with np.load(args.pairs, allow_pickle=False) as data:
            source, target = data["source"], data["target"]
        provenance = {"pairs_sha256": sha256(args.pairs)}
    value, report = robust_align(source, target, args.mode, args.threshold, args.iterations, args.min_inliers)
    if report["inlier_ratio"] < args.min_inlier_ratio:
        raise ValueError("Alignment inlier ratio below acceptance threshold; do not fuse this scene")
    write_json(args.out, {
        "schema_version": 1, "convention": "semantic_from_gaussian", "target_units": "meters",
        "transform": value, "report": report,
        "trajectory": str(Path(args.trajectory).resolve()), "trajectory_sha256": sha256(args.trajectory),
        "provenance": provenance,
    })
    print(f"Alignment: {report['inliers']}/{report['pairs']} inliers, RMSE={report['inlier_rmse']:.6f} m, scale={value['scale']:.6f}")


if __name__ == "__main__":
    main()
