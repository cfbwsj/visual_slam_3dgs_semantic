import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("plyfile", reason="Install requirements-fusion.txt for semantic Gaussian tests")
from plyfile import PlyData

from vslam.semantic.attach_gaussians import attach, interpolate_features
from vslam.semantic.demo import create_fixture
from vslam.semantic.evaluate_query import evaluate
from vslam.semantic.gaussian_io import highlight_gaussians
from vslam.semantic.query import encode_text, localize, score_features
from vslam.semantic.render_query import camera_matrices
from vslam.semantic.schema import load_map, sha256


def test_distance_observation_quality_weighting_and_radius():
    semantic = dict(points=np.array([[-.01, 0, 0], [.01, 0, 0]]), features=np.eye(2),
                    observations=np.array([1, 100]), quality=np.array([1., .5]))
    _, result = next(interpolate_features(np.array([[0., 0, 0], [1, 0, 0]]), semantic, radius=.1, sigma=.1, k=4, observation_cap=4))
    # Same distance, capped observations * quality => weights 1:2.
    np.testing.assert_allclose(result["features"][0], np.array([1, 2]) / np.sqrt(5))
    assert result["valid"].tolist() == [True, False]
    assert result["neighbor_count"].tolist() == [2, 0]
    assert np.isfinite(result["features"]).all()
    assert not result["features"][1].any()
    _, result = next(interpolate_features(np.array([[-.01, 0, 0]]), semantic, radius=.015, k=1))
    np.testing.assert_allclose(result["features"], [[1, 0]])


def test_opposing_features_cannot_become_a_valid_query():
    semantic = dict(points=np.array([[-.01, 0, 0], [.01, 0, 0]]), features=np.array([[1., 0], [-1., 0]]),
                    observations=np.ones(2), quality=np.ones(2))
    _, result = next(interpolate_features(np.zeros((1, 3)), semantic, k=2, min_coherence=0))
    assert not result["valid"][0]
    scores, selected = score_features(result["features"], [[1, 0]], result["valid"], np.ones(1), threshold=-1)
    assert not selected[0]
    assert np.isfinite(scores).all()


def test_query_rejects_ties_unknowns_and_dimension_mismatch():
    features = np.array([[1., 0], [1, 1], [0, 0], [0, 1]])
    scores, selected = score_features(features, np.eye(2), np.ones(4, bool), np.ones(4), threshold=-1)
    assert selected.tolist() == [True, False, False, False]
    assert scores[0, 0] == pytest.approx(1)
    with pytest.raises(ValueError, match="dimensions"):
        score_features(features, np.eye(3), np.ones(4, bool), np.ones(4))


def test_localization_separates_objects_and_removes_speckles():
    points = np.array([[.01, .01, .01], [.02, .01, .01], [1, 1, 1], [1.01, 1, 1], [4, 4, 4]])
    selected, objects = localize(points, np.ones(5, bool), voxel_size=.1, min_component_size=2)
    assert selected.tolist() == [True, True, True, True, False]
    assert len(objects) == 2
    np.testing.assert_allclose(objects[0]["centroid_m"], [.015, .01, .01])
    selected, objects = localize(points, np.zeros(5, bool))
    assert not selected.any() and objects == []


def test_highlight_preserves_gaussian_geometry_sh_layout_and_source(tmp_path):
    create_fixture(tmp_path)
    source, destination = tmp_path / "gaussians.ply", tmp_path / "highlighted.ply"
    before = sha256(source)
    selection = np.zeros(190, bool)
    selection[:10] = True
    highlight_gaussians(source, destination, selection)
    a, b = PlyData.read(source)["vertex"].data, PlyData.read(destination)["vertex"].data
    assert a.dtype == b.dtype and sha256(source) == before
    for name in a.dtype.names:
        np.testing.assert_array_equal(a[name][~selection], b[name][~selection])
        if not name.startswith("f_"):
            np.testing.assert_array_equal(a[name], b[name])
        elif name.startswith("f_rest_"):
            assert not b[name][selection].any()


@pytest.mark.parametrize("missing", [False, True])
def test_fusion_refuses_wrong_or_missing_trajectory_provenance(tmp_path, missing):
    truth = create_fixture(tmp_path)
    path = tmp_path / "semantic_map.npz"
    if missing:
        with np.load(path) as data:
            fields = {key: data[key] for key in data.files if key != "trajectory_sha256"}
        np.savez(path, **fields)
    alignment = dict(schema_version=1, convention="semantic_from_gaussian", target_units="meters", trajectory_sha256="wrong", transform=truth)
    (tmp_path / "alignment.json").write_text(json.dumps(alignment))
    with pytest.raises(ValueError, match="trajectory"):
        attach(tmp_path / "gaussians.ply", path, tmp_path / "alignment.json", tmp_path / "scene")
    assert not (tmp_path / "scene/manifest.json").exists()


def test_text_model_identity_and_zero_map_features(tmp_path):
    create_fixture(tmp_path)
    with pytest.raises(ValueError, match="model/names"):
        encode_text(["chair", "table", "wall"], "ViT-B/32", "unused", tmp_path / "text_features.npz")
    path = tmp_path / "semantic_map.npz"
    with np.load(path) as data:
        fields = {key: data[key] for key in data.files}
    fields["features"][0] = 0
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="zero feature"):
        load_map(path)


def test_renderer_camera_projection_matches_pinhole():
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec([.1, .2, -.3]).as_matrix()
    center = np.array([2, -3, 1.])
    camera = dict(width=640, height=480, fx=500, fy=510, rotation=R, position=center)
    width, height, view, projection, _ = camera_matrices(camera, resolution_scale=2)
    point_camera = np.array([.2, -.1, 2.])
    point_world = R @ point_camera + center
    homogeneous = np.r_[point_world, 1]
    np.testing.assert_allclose((view @ homogeneous)[:3], point_camera)
    clip = projection @ view @ homogeneous
    pixels = (clip[:2] / clip[3] + 1) * [width / 2, height / 2]
    np.testing.assert_allclose(pixels, [185, 107.25])


def test_query_metrics_include_unmatched_positives_as_false_negatives():
    result = evaluate(np.array([True, True, False, False, True]), np.array([1, 0, 1, 0, -1]),
                      np.array([True, True, False, True, True]))
    assert [result[key] for key in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert result["precision"] == .5 and result["recall"] == .5
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["semantic_coverage_on_annotated"] == .75


def test_empty_positive_query_has_defined_metric_behavior():
    result = evaluate(np.array([False]), np.array([0]), np.array([True]))
    assert result["precision"] is None and result["recall"] is None and result["iou"] is None
    with pytest.raises(ValueError, match="No annotated"):
        evaluate(np.array([False]), np.array([-1]), np.array([True]))


def test_cpu_demo_end_to_end_and_changed_ply_guard(tmp_path):
    out = tmp_path / "demo"
    run = subprocess.run([sys.executable, "-m", "vslam.semantic.demo", "--out", str(out)], text=True, capture_output=True)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads((out / "validation.json").read_text())
    assert report["passed"] and report["selected_chair"] == 57
    features = np.load(out / "scene/features.npy", mmap_mode="r")
    with np.load(out / "scene/geometry.npz") as data:
        assert int(data["valid"].sum()) == 177
        assert not features[~data["valid"]].any()
    # A changed/reordered trained model cannot reuse old row-indexed semantic features.
    with (out / "gaussians.ply").open("ab") as f:
        f.write(b"\n")
    run = subprocess.run([sys.executable, "-m", "vslam.semantic.query", "--map", str(out / "scene"),
                          "--export-gaussians", "--out", str(out / "changed")], text=True, capture_output=True)
    assert run.returncode != 0 and "Gaussian file changed" in run.stderr
