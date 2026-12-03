"""Render an original/highlighted PLY using the optional official CUDA renderer."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from vslam.semantic.gaussian_io import read_gaussians, sh_degree


def camera_matrices(camera, resolution_scale=1.0, near=0.01, far=100.0):
    if not np.isfinite([resolution_scale, near, far]).all() or resolution_scale <= 0 or not 0 < near < far:
        raise ValueError("Invalid camera resolution or clipping planes")
    R, center = np.asarray(camera["rotation"], float), np.asarray(camera["position"], float)
    if R.shape != (3, 3) or center.shape != (3,) or not np.isfinite(center).all() or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError("cameras.json must contain a proper camera-to-world rotation and position")
    if not np.isfinite([camera[key] for key in ("fx", "fy", "width", "height")]).all() or min(camera[key] for key in ("fx", "fy", "width", "height")) <= 0:
        raise ValueError("Invalid camera intrinsics")
    width, height = max(1, round(camera["width"] / resolution_scale)), max(1, round(camera["height"] / resolution_scale))
    fx, fy = float(camera["fx"]), float(camera["fy"])
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = R.T, -R.T @ center
    # Official 3DGS cameras use centered pinhole intrinsics and positive camera z.
    projection = np.zeros((4, 4))
    projection[0, 0], projection[1, 1] = 2 * fx / camera["width"], 2 * fy / camera["height"]
    projection[2, 2], projection[2, 3], projection[3, 2] = far / (far - near), -far * near / (far - near), 1
    return width, height, view, projection, center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="third_party/gaussian-splatting")
    parser.add_argument("--gaussians", required=True, help="Original or highlighted Graphdeco PLY")
    parser.add_argument("--cameras", required=True, help="cameras.json from the SAME trained model")
    parser.add_argument("--view-index", type=int, default=0, help="List index in cameras.json, not camera id")
    parser.add_argument("--all-views", action="store_true", help="Render all cameras in image-name order; --out is a directory")
    parser.add_argument("--resolution-scale", type=float, default=2)
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--far", type=float, default=100)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / "gaussian_renderer" / "__init__.py").exists():
        parser.error("--repo must point to the official gaussian-splatting checkout")
    cameras = json.loads(Path(args.cameras).read_text(encoding="utf-8"))
    if not 0 <= args.view_index < len(cameras):
        parser.error("--view-index is out of range")
    ply, _ = read_gaussians(args.gaussians)
    degree = sh_degree(ply["vertex"].data)
    del ply
    sys.path.insert(0, str(repo))
    import torch
    from PIL import Image
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render

    if not torch.cuda.is_available():
        raise RuntimeError("Official Gaussian rasterization requires CUDA; use query.ply for CPU point-cloud inspection")
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device="cuda")
    pipeline = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
    gaussians = GaussianModel(degree)
    gaussians.load_ply(args.gaussians)
    background = tensor([1., 1., 1.] if args.white_background else [0., 0., 0.])
    indices = sorted(range(len(cameras)), key=lambda i: cameras[i].get("img_name", str(i))) if args.all_views else [args.view_index]
    records = []
    for number, index in enumerate(indices):
        width, height, view, projection, center = camera_matrices(cameras[index], args.resolution_scale, args.near, args.far)
        camera = SimpleNamespace(
            image_width=width, image_height=height,
            FoVx=float(2 * np.arctan(1 / projection[0, 0])), FoVy=float(2 * np.arctan(1 / projection[1, 1])),
            world_view_transform=tensor(view.T.copy()), full_proj_transform=tensor((projection @ view).T.copy()),
            camera_center=tensor(center), image_name=cameras[index].get("img_name", "query"),
        )
        with torch.inference_mode():
            rgb = render(camera, gaussians, pipeline, background)["render"]
            pixels = (rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        output = Path(args.out) / f"{number:05d}.png" if args.all_views else Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(output)
        records.append({"file": output.name, "camera_index": index, "image_name": camera.image_name})
    if args.all_views:
        (Path(args.out) / "frames.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Rendered {len(indices)} view(s) to {args.out}")


if __name__ == "__main__":
    main()
