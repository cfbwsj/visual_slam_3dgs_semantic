"""Small shared data contracts. Heavy SAM/CLIP dependencies stay optional."""
import hashlib
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_map(path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    points, features = result["points"], result["features"]
    n = len(points)
    if points.shape != (n, 3) or features.ndim != 2 or features.shape[0] != n or features.shape[1] < 1 or n == 0:
        raise ValueError("Semantic map needs nonempty points[N,3], features[N,D]")
    if not np.isfinite(points).all() or not np.isfinite(features).all():
        raise ValueError("Non-finite semantic map values")
    counts = result["observations"]
    if counts.shape != (n,) or not np.isfinite(counts).all() or (counts < 1).any():
        raise ValueError("observations must be a positive count for each semantic voxel")
    quality = np.asarray(result.get("quality", np.ones(n)), float)
    if quality.shape != (n,) or not np.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError("quality must be in [0,1]")
    norms = np.linalg.norm(features, axis=1)
    if (norms < 1e-8).any():
        raise ValueError("Semantic map contains zero feature vectors; rebuild it")
    result["features"] = (features / norms[:, None]).astype(np.float32)
    result["quality"] = quality
    result["clip_model"] = str(result["clip_model"].item())
    return result


def trajectory_hash(data):
    if "trajectory_sha256" in data:
        return str(data["trajectory_sha256"].item())
    # Legacy maps are readable for queries, but their old world frame cannot be verified.
    raise ValueError("Map has no trajectory_sha256; rebuild stage 6 with current build_map before fusion")
