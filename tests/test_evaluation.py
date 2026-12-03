import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vslam.evaluation.evaluate_trajectory import evaluate


def test_metric_evaluation_removes_rigid_frame_change_but_not_scale_error():
    poses = np.repeat(np.eye(4)[None], 20, axis=0)
    poses[:, :3, 3] = np.random.default_rng(42).normal(size=(20, 3))
    reference = poses.copy()
    R = Rotation.from_euler("xyz", [0.2, -0.4, 0.1]).as_matrix()
    reference[:, :3, 3] = poses[:, :3, 3] @ R.T + [1, 2, 3]
    stamps = np.arange(20) * 0.1
    report, *_ = evaluate(stamps, poses, stamps + 0.001, reference)
    assert report["ate_rmse_m"] < 1e-10
    poses[:, :3, 3] *= 1.5
    report, *_ = evaluate(stamps, poses, stamps + 0.001, reference)
    assert report["ate_rmse_m"] > 0.1


def test_metric_evaluation_requires_timestamp_overlap():
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    with pytest.raises(ValueError, match="associated"):
        evaluate(np.arange(5), poses, np.arange(5) + 100, poses)
