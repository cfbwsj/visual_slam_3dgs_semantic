#!/usr/bin/env python3
"""Export the documented TUM full_run into small, auditable GitHub assets.

Run from the repository root. Requires the actual 3,000/7,000-iteration
evaluations, not synthetic data. No model weights or raw dataset are exported.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/full_run"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    run, out = args.run, args.out
    assets, results = out / "assets", out / "results"
    assets.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    validation = read_json(run / "validation.json")
    if not validation["passed"]:
        raise ValueError("The source run has not passed validation")
    means = read_json(run / "3dgs/results.json")
    views = read_json(run / "3dgs/per_view.json")
    names = sorted(views["ours_7000"]["PSNR"])
    cameras = read_json(run / "3dgs/cameras.json")
    # Official scene loader exports test cameras first, in sorted image order.
    # Verify the expected every-eighth split instead of silently mislabelling.
    camera_names = sorted(c["img_name"] for c in cameras)
    held_out = camera_names[::8]
    if [c["img_name"] for c in cameras[:len(names)]] != held_out:
        raise ValueError("Camera ordering differs from the documented evaluation split")
    if len(names) != len(held_out):
        raise ValueError("Per-view metrics do not match the camera split")
    with (run / "scene/frames.csv").open(newline="") as handle:
        frame_sources = {row["name"]: row for row in csv.DictReader(handle)}
    rows = []
    for i, name in enumerate(names):
        row = {"test_view": name, "source_frame": held_out[i],
               "source_timestamp": float(frame_sources[held_out[i]]["timestamp"])}
        for iteration in (3000, 7000):
            for metric in ("PSNR", "SSIM", "LPIPS"):
                row[f"{metric}_{iteration}"] = views[f"ours_{iteration}"][metric][name]
        rows.append(row)
    for iteration in (3000, 7000):
        for metric in ("PSNR", "SSIM", "LPIPS"):
            values = [row[f"{metric}_{iteration}"] for row in rows]
            if not np.isfinite(values).all() or not np.isclose(
                np.mean(values), means[f"ours_{iteration}"][metric], atol=1e-5, rtol=0
            ):
                raise ValueError(f"Inconsistent {iteration} {metric} metrics")
    with (results / "per_view.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    semantic = read_json(run / "semantic/report.json")
    alignment = read_json(run / "alignment.json")
    summary = {
        "dataset": "TUM RGB-D freiburg1_xyz",
        "validated_at": validation["checked_at"],
        "source_run": run.name,
        "validation": validation,
        "source_versions": read_json(Path("configs/source_versions.json")),
        "hardware": read_json(Path("outputs/setup/hardware.json")),
        "input_data": read_json(run / "input/data_report.json"),
        "protocol": {
            "registered_cameras": len(cameras), "training_views": len(cameras) - len(names),
            "held_out_views": len(names), "holdout_every_n": 8,
            "colmap_uses_all_views": True, "semantic_uses_full_sequence": True,
            "image_downsample_factor": 2, "independent_semantic_ground_truth": False,
            "checkpoint_comparison": "Two checkpoints of one 7000-iteration training run; not independent runs",
            "densify_until_iteration": 3500,
        },
        "trajectory": {key: read_json(run / key / "evaluation.json") for key in ("vo", "orbslam3")},
        "two_view_geometry": read_json(run / "geometry/report.json"),
        "two_view_ba": read_json(run / "ba/report.json"),
        "alignment": alignment["report"],
        "rendering_mean": means, "rendering_per_view": rows,
        "semantic_map": {k: v for k, v in semantic.items() if k != "frame_reports"},
        "semantic_gaussians": read_json(run / "semantic_gaussians/report.json"),
        "queries": {},
        "single_frame_observation": read_json(Path("outputs/setup/semantic_batch_comparison.json")),
    }
    summary["single_frame_observation"]["configuration_caveat"] = (
        "batch=1/offload versus batch=16/keep models on device; two factors changed; one run each"
    )
    for query in ("monitor", "keyboard", "chair"):
        report = read_json(run / f"query_{query}/report.json")
        summary["queries"][query] = {k: report[k] for k in (
            "selected_points", "raw_selected_points", "valid_points", "threshold", "margin",
            "candidates", "min_component_size", "score_type")}
        summary["queries"][query]["connected_components"] = len(report["objects"])
    save_json(results / "tum_fr1_xyz.json", summary)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold"})
    colors = {3000: "#65758b", 7000: "#126d98"}
    worst = min(rows, key=lambda row: row["PSNR_7000"])
    best = max(rows, key=lambda row: row["PSNR_7000"])
    worst_index = rows.index(worst)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for ax, metric, suffix in zip(axes, ("PSNR", "SSIM", "LPIPS"), ("dB, higher is better", "higher is better", "lower is better")):
        for iteration in (3000, 7000):
            y = [row[f"{metric}_{iteration}"] for row in rows]
            ax.plot(range(len(rows)), y, "o-", color=colors[iteration], linewidth=2,
                    label=f"{iteration:,} iterations | mean {means[f'ours_{iteration}'][metric]:.4f}")
        ax.set_ylabel(metric)
        ax.set_title(suffix, loc="left", fontsize=10, weight="normal")
        ax.axvspan(worst_index - 0.25, worst_index + 0.25, color="#fce9e5", zorder=0)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="lower right" if metric != "LPIPS" else "upper right", fontsize=9)
    axes[-1].set_xticks(range(len(rows)), [Path(row["source_frame"]).stem for row in rows])
    axes[-1].set_xlabel("Source frame (all 10 held-out views, no exclusions)")
    fig.suptitle("Rendering quality: 3,000 vs 7,000 iterations\n"
                 f"TUM fr1_xyz | same run, same views | shaded: lowest PSNR at {Path(worst['source_frame']).stem}", fontsize=15)
    fig.savefig(assets / "rendering_metrics.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for key, color, label in (("vo", "#b36e24", "RGB-D VO"), ("orbslam3", "#126d98", "ORB-SLAM3")):
        data = np.load(run / key / "evaluation.npz")
        axes[0].plot(data["timestamps"] - data["timestamps"][0], data["errors"] * 100,
                     label=label, color=color, linewidth=1.6)
        values = [summary["trajectory"][key][f"ate_{stat}_m"] * 100 for stat in ("rmse", "median", "max")]
        positions = np.arange(3) + (-0.19 if key == "vo" else 0.19)
        bars = axes[1].bar(positions, values, width=0.36, label=label, color=color)
        axes[1].bar_label(bars, fmt="%.2f", padding=3)
    axes[0].set(xlabel="Time since first associated pose (s)", ylabel="ATE (cm)", title="Per-pose position error")
    axes[1].set(xticks=np.arange(3), xticklabels=["RMSE", "Median", "Maximum"], ylabel="ATE (cm)", title="All 790 matched poses")
    axes[1].set_ylim(0, 12)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)
    fig.suptitle("Trajectory accuracy | SE(3) alignment, no scale fit, no outlier removal", fontsize=14)
    fig.savefig(assets / "trajectory_accuracy.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    for i, (row, label) in enumerate(((worst, "Lowest PSNR"), (best, "Highest PSNR"))):
        for j, (directory, title) in enumerate((("ours_7000/gt", "Reference RGB"), ("ours_3000/renders", "3,000 iterations"), ("ours_7000/renders", "7,000 iterations"))):
            axes[i, j].imshow(plt.imread(run / "3dgs/test" / directory / row["test_view"]))
            caption = title
            if j:
                iteration = 3000 if j == 1 else 7000
                caption += f" | PSNR {row[f'PSNR_{iteration}']:.2f} dB"
            else:
                caption += f" | {row['source_frame']}"
            axes[i, j].set_title(caption, fontsize=10)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(label, fontsize=12)
    fig.suptitle("Range of reconstruction quality: worst and best held-out views", fontsize=15)
    fig.savefig(assets / "reconstruction_cases.png", dpi=150)
    plt.close(fig)

    for name in ("overview.png", "semantic_queries.png", "trajectories.png", "walkthrough.mp4"):
        shutil.copyfile(run / "report" / name, assets / name)
    source_paths = ["validation.json", "input/data_report.json", "3dgs/results.json", "3dgs/per_view.json", "3dgs/cameras.json",
                    "scene/frames.csv", "vo/evaluation.json", "orbslam3/evaluation.json",
                    "vo/evaluation.npz", "orbslam3/evaluation.npz", "alignment.json",
                    "geometry/report.json", "ba/report.json", "semantic/report.json",
                    "semantic_gaussians/report.json"]
    source_paths += [f"query_{query}/report.json" for query in ("monitor", "keyboard", "chair")]
    save_json(results / "source_hashes.json", {
        "relative_to": "local full_run directory (raw outputs not committed)",
        "sha256": {name: hashlib.sha256((run / name).read_bytes()).hexdigest() for name in source_paths},
    })
    print(f"Exported {len(rows)} held-out views, 7 assets and numerical evidence to {out}")


if __name__ == "__main__":
    main()
