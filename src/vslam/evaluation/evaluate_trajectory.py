"""One-to-one timestamp association and rigid, metric ATE (no scale fitting)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vslam.common import read_tum, write_json
from vslam.data.association import associate
from vslam.geometry.alignment import apply_similarity, fit_similarity


def evaluate(times, poses, reference_times, reference_poses, tolerance=0.02):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Timestamp tolerance must be positive")
    pairs = associate(sorted(zip(times, range(len(times)))),
                      sorted(zip(reference_times, range(len(reference_times)))), tolerance)
    if len(pairs) < 3:
        raise ValueError("Need at least three associated poses")
    ids = np.array([p[1] for p in pairs])
    refs = np.array([p[3] for p in pairs])
    estimate, truth = poses[ids, :3, 3], reference_poses[refs, :3, 3]
    alignment = fit_similarity(estimate, truth, mode="se3")
    aligned = apply_similarity(estimate, alignment)
    errors = np.linalg.norm(aligned - truth, axis=1)
    report = {
        "alignment": "SE(3), least squares over all matched poses; no scale correction or outlier removal",
        "associated_poses": len(pairs), "estimated_poses": len(poses),
        "association_coverage": len(pairs) / len(poses),
        "timestamp_tolerance_s": tolerance,
        "max_timestamp_difference_s": max(abs(p[0] - p[2]) for p in pairs),
        "ate_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "ate_mean_m": float(errors.mean()), "ate_median_m": float(np.median(errors)),
        "ate_max_m": float(errors.max()), "transform": alignment,
    }
    return report, times[ids], aligned, truth, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--groundtruth", required=True)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report, stamps, aligned, truth, errors = evaluate(
        *read_tum(args.trajectory), *read_tum(args.groundtruth), args.tolerance)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "evaluation.json", report)
    np.savez_compressed(out / "evaluation.npz", timestamps=stamps, aligned=aligned, groundtruth=truth, errors=errors)
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    ax.plot(*truth.T, label="Ground truth", color="#334155", linewidth=1.5)
    ax.plot(*aligned.T, label="Estimated (SE3 aligned)", color="#0891b2", linewidth=1.2)
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="Metric trajectory")
    ax.set_box_aspect(np.maximum(np.ptp(truth, axis=0), 0.1))
    ax.legend(fontsize=8)
    ax = fig.add_subplot(122)
    ax.plot(stamps - stamps[0], errors * 100, color="#0891b2")
    ax.set(xlabel="Time (s)", ylabel="Absolute position error (cm)",
           title=f"ATE RMSE: {report['ate_rmse_m'] * 100:.2f} cm | {len(stamps)} poses")
    ax.grid(alpha=0.2)
    fig.savefig(out / "evaluation.png", dpi=160)
    plt.close(fig)
    print(report)


if __name__ == "__main__":
    main()
