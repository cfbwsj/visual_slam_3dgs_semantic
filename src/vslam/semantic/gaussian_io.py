"""Graphdeco Gaussian PLY I/O; do not flatten ellipsoids into colored points."""
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.special import expit

SH_C0 = 0.28209479177387814


def read_gaussians(path):
    ply = PlyData.read(path)
    vertices = ply["vertex"].data
    names = vertices.dtype.names
    required = ["x", "y", "z", "opacity"] + [f"{prefix}_{i}" for prefix, n in (("f_dc", 3), ("scale", 3), ("rot", 4)) for i in range(n)]
    if not len(vertices) or not set(required).issubset(names):
        raise ValueError("Need a trained Graphdeco Gaussian PLY with SH, log-scale, opacity and quaternion fields")
    for name in names:
        if vertices[name].dtype.kind not in "fiu" or vertices[name].ndim != 1 or not np.isfinite(vertices[name]).all():
            raise ValueError(f"Invalid Gaussian property: {name}")
    rotation = np.column_stack([vertices[f"rot_{i}"] for i in range(4)])
    if (np.linalg.norm(rotation, axis=1) < 1e-8).any():
        raise ValueError("Gaussian quaternion cannot be zero")
    scales = np.column_stack([vertices[f"scale_{i}"] for i in range(3)]).astype(float)
    if ((scales > 80) | (scales < -80)).any():
        raise ValueError("Gaussian log-scale is outside the supported numerical range")
    points = np.column_stack([vertices[name] for name in ("x", "y", "z")]).astype(float)
    colors = np.clip(0.5 + SH_C0 * np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)]), 0, 1)
    sh_degree(vertices)
    return ply, {"points": points, "colors": (255 * colors).astype(np.uint8), "opacity": expit(vertices["opacity"])}


def sh_degree(vertices):
    rest = {name for name in vertices.dtype.names if name.startswith("f_rest_")}
    degree = int(round(np.sqrt(len(rest) / 3 + 1) - 1))
    if degree not in range(4) or len(rest) != 3 * ((degree + 1) ** 2 - 1) or rest != {f"f_rest_{i}" for i in range(len(rest))}:
        raise ValueError("Incomplete SH coefficient layout (supported SH degree: 0..3)")
    return degree


def highlight_gaussians(source, destination, selected, color=(1., 0.12, 0.04)):
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Highlight output must not overwrite the original model")
    ply, geometry = read_gaussians(source)
    selected = np.asarray(selected, bool)
    if selected.shape != (len(geometry["points"]),):
        raise ValueError("Selection must contain one flag per original Gaussian")
    # Copy even if plyfile mmap'd the source. Preserve all other attributes and vertex order.
    vertices = ply["vertex"].data.copy()
    for i, channel in enumerate(color):
        vertices[f"f_dc_{i}"][selected] = (channel - 0.5) / SH_C0
    for name in vertices.dtype.names:
        if name.startswith("f_rest_"):
            vertices[name][selected] = 0  # Constant highlight, independent of viewing direction.
    ply["vertex"].data = vertices
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    ply.write(destination)
