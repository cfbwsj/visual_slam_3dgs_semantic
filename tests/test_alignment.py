import csv
import struct

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vslam.cli.align_scene import camera_pairs
from vslam.geometry.alignment import apply_similarity, fit_similarity, inverse_similarity, robust_align
from vslam.reconstruction.colmap import read_images


@pytest.mark.parametrize("mode,scale", [("se3", 1), ("sim3", 2.4)])
def test_alignment_recovers_transform_with_outliers(mode, scale):
    rng = np.random.default_rng(6)
    points = rng.normal(size=(60, 3))
    truth = dict(scale=scale, rotation=Rotation.from_rotvec([.3, -.1, .2]).as_matrix().tolist(), translation=[1, 2, -3])
    target = apply_similarity(points, truth)
    noisy = target + rng.normal(0, .001, target.shape)
    noisy[:12] += rng.normal(4, 1, (12, 3))
    result, report = robust_align(points, noisy, mode=mode, threshold=.01)
    assert report["inliers"] == 48
    assert report["inlier_rmse"] < .003
    assert np.allclose(apply_similarity(points, result), target, atol=.002)
    assert np.allclose(apply_similarity(target, inverse_similarity(truth)), points)


def test_alignment_rejects_collinear_motion_but_accepts_plane():
    line = np.column_stack([np.arange(10), np.zeros((10, 2))])
    with pytest.raises(ValueError, match="collinear"):
        robust_align(line, line)
    plane = np.random.default_rng(0).normal(size=(12, 3))
    plane[:, 2] = 0
    assert fit_similarity(plane, plane)["scale"] == pytest.approx(1)


def test_alignment_does_not_fit_reflection_as_rotation():
    source = np.random.default_rng(10).normal(size=(80, 3))
    reflected = source * [-1, 1, 1]
    result = fit_similarity(source, reflected)
    assert np.linalg.det(result["rotation"]) == pytest.approx(1)
    assert np.mean(np.linalg.norm(apply_similarity(source, result) - reflected, axis=1)) > .5
    with pytest.raises(ValueError, match="Too few"):
        robust_align(source, reflected, threshold=.001, min_inliers=50)


@pytest.mark.parametrize("binary", [True, False])
def test_colmap_world_to_camera_pose_and_empty_observations(tmp_path, binary):
    # 90 degrees about z, t=(1,2,3): center=(-2,1,-3).
    q = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    if binary:
        with (tmp_path / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<idddddddi", 12, *q, 1., 2., 3., 5))
            f.write(b"folder/image.png\0")
            f.write(struct.pack("<Q", 0))
    else:
        (tmp_path / "images.txt").write_text(f"# pose\n12 {' '.join(map(str, q))} 1 2 3 5 folder/image.png\n\n")
    images, _ = read_images(tmp_path)
    assert images[0]["name"] == "folder/image.png"
    np.testing.assert_allclose(images[0]["center"], [-2, 1, -3], atol=1e-12)


def test_colmap_truncated_binary_rejected(tmp_path):
    (tmp_path / "images.bin").write_bytes(struct.pack("<Q", 1) + b"short")
    with pytest.raises(ValueError, match="Truncated"):
        read_images(tmp_path)


def test_timestamp_matching_is_one_to_one(tmp_path):
    (tmp_path / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 -1 0 0 1 b.png\n\n")
    (tmp_path / "trajectory.txt").write_text("1.0 2 3 4 0 0 0 1\n")
    with (tmp_path / "frames.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "timestamp"])
        writer.writerows([["a.png", 1.001], ["b.png", 1.002]])
    source, target, report = camera_pairs(tmp_path, tmp_path / "frames.csv", tmp_path / "trajectory.txt")
    assert source.shape == (1, 3)
    assert target.tolist() == [[2, 3, 4]]
    assert report["unmatched_names"] == ["b.png"]
