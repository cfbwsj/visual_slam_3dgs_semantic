"""Read COLMAP registered image poses, without requiring pycolmap."""
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _pose(name, q_wxyz, t):
    q, t = np.asarray(q_wxyz, float), np.asarray(t, float)
    if not np.isfinite(q).all() or not np.isfinite(t).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError(f"Invalid COLMAP pose: {name}")
    R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    return {"name": name, "center": -R.T @ t, "rotation_wc": R.T}


def _read(stream, fmt):
    size = struct.calcsize("<" + fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated COLMAP images.bin")
    return struct.unpack("<" + fmt, data)


def read_images(model):
    model = Path(model)
    binary, ascii_path = model / "images.bin", model / "images.txt"
    result = []
    if binary.exists():
        with binary.open("rb") as f:
            for _ in range(_read(f, "Q")[0]):
                row = _read(f, "idddddddi")
                name = bytearray()
                while True:
                    char = f.read(1)
                    if not char:
                        raise ValueError("Truncated COLMAP image name")
                    if char == b"\0":
                        break
                    name.extend(char)
                result.append(_pose(name.decode("utf-8"), row[1:5], row[5:8]))
                n = _read(f, "Q")[0]
                # x(double), y(double), point3D_id(int64); reject truncated final observations.
                end = f.tell() + 24 * n
                if end > binary.stat().st_size:
                    raise ValueError("Truncated COLMAP observations")
                f.seek(end)
        source = binary
    elif ascii_path.exists():
        with ascii_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                fields = line.strip().split(maxsplit=9)
                if len(fields) != 10:
                    raise ValueError("Invalid COLMAP images.txt pose line")
                result.append(_pose(fields[9], list(map(float, fields[1:5])), list(map(float, fields[5:8]))))
                # Consume the observation line, including an empty one.
                if f.readline() == "":
                    raise ValueError("Missing COLMAP observations line")
        source = ascii_path
    else:
        raise FileNotFoundError(f"No images.bin/images.txt under {model}")
    if not result or len({r["name"] for r in result}) != len(result):
        raise ValueError("Empty model or duplicate image names")
    return result, source
