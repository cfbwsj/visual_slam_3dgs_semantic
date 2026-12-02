"""Robust SE(3)/Sim(3): p_target = scale * R @ p_source + t."""
import numpy as np


def validate_transform(value):
    scale = float(value["scale"])
    R, t = np.asarray(value["rotation"], float), np.asarray(value["translation"], float)
    if not np.isfinite(scale) or scale <= 0 or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("Invalid similarity transform")
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError("Transform contains non-finite values")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1, atol=1e-6):
        raise ValueError("Rotation must be orthonormal with determinant +1")
    return scale, R, t


def apply_similarity(points, value):
    scale, R, t = validate_transform(value)
    return scale * np.asarray(points) @ R.T + t


def inverse_similarity(value):
    scale, R, t = validate_transform(value)
    return {"scale": 1 / scale, "rotation": R.T.tolist(), "translation": (-R.T @ t / scale).tolist()}


def _points(source, target):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.ndim != 2 or source.shape[1] != 3 or target.shape != source.shape or len(source) < 3:
        raise ValueError("Need at least three paired Nx3 points")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Correspondences must be finite")
    for points in (source, target):
        singular = np.linalg.svd(points - points.mean(0), compute_uv=False)
        if singular[0] < 1e-10 or singular[1] < 1e-3 * singular[0]:
            raise ValueError("Correspondences are coincident or nearly collinear; collect wider camera motion")
    return source, target


def fit_similarity(source, target, mode="sim3"):
    source, target = _points(source, target)
    if mode not in ("se3", "sim3"):
        raise ValueError("mode must be se3 or sim3")
    sx, sy = source.mean(0), target.mean(0)
    x, y = source - sx, target - sy
    U, singular, Vt = np.linalg.svd(y.T @ x / len(x))
    signs = np.array([1., 1., np.linalg.det(U @ Vt)])
    R = (U * signs) @ Vt
    scale = float(singular @ signs / np.mean(np.sum(x * x, axis=1))) if mode == "sim3" else 1.
    result = {"scale": scale, "rotation": R.tolist(), "translation": (sy - scale * R @ sx).tolist()}
    validate_transform(result)
    return result


def robust_align(source, target, mode="sim3", threshold=0.05, iterations=1000, min_inliers=6, seed=0):
    source, target = _points(source, target)
    if not np.isfinite(threshold) or threshold <= 0 or iterations < 1 or not 3 <= min_inliers <= len(source):
        raise ValueError("Invalid RANSAC threshold, iterations, or min_inliers")
    rng, best, best_key = np.random.default_rng(seed), None, (-1, -np.inf)
    for _ in range(iterations):
        index = rng.choice(len(source), 3, replace=False)
        try:
            candidate = fit_similarity(source[index], target[index], mode)
        except ValueError:
            continue
        errors = np.linalg.norm(apply_similarity(source, candidate) - target, axis=1)
        mask = errors <= threshold
        key = (int(mask.sum()), -float(np.median(errors[mask])) if mask.any() else -np.inf)
        if key > best_key:
            best, best_key = mask, key
    if best is None or best.sum() < min_inliers:
        raise ValueError("Too few alignment inliers; check timestamps, scene identity, scale and trajectory")
    # Refit until the consensus is stable. Never emit a transform fitted to a different mask.
    for _ in range(30):
        value = fit_similarity(source[best], target[best], mode)
        errors = np.linalg.norm(apply_similarity(source, value) - target, axis=1)
        mask = errors <= threshold
        if mask.sum() < min_inliers:
            raise ValueError("Too few inliers after alignment refinement")
        if np.array_equal(mask, best):
            break
        best = mask
    else:
        raise ValueError("Alignment consensus did not converge")
    report = {
        "mode": mode, "threshold_target_units": threshold, "pairs": len(source),
        "inliers": int(mask.sum()), "inlier_ratio": float(mask.mean()),
        "inlier_rmse": float(np.sqrt(np.mean(errors[mask] ** 2))),
        "all_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "inlier_max_error": float(errors[mask].max()),
        "residuals": errors.tolist(), "inlier_mask": mask.tolist(),
    }
    return value, report
