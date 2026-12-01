import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from vslam.common import project, write_json, write_ply


def synthetic(seed=0, outlier_fraction=0.0):
    # 构造 4 个相机视角和已知三维点，用于验证 BA。
    rng = np.random.default_rng(seed)
    K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
    X = rng.uniform([-1., -0.8, 3.], [1., 0.8, 5.], size=(60, 3))
    cameras = np.zeros((4, 6))  # 每台相机的旋转向量和位移向量
    cameras[:, 3] = -np.arange(4) * 0.25
    ci = np.repeat(np.arange(4), len(X))
    pi = np.tile(np.arange(len(X)), 4)

    clean = np.concatenate([project(K, X + c[3:]) for c in cameras])
    uv = clean + rng.normal(0, 0.5, clean.shape)
    bad = rng.choice(len(uv), int(len(uv) * outlier_fraction), replace=False)
    uv[bad] += rng.normal(0, 25, (len(bad), 2))

    # 给初始位姿和三维点加小扰动，模拟真实优化的初值误差。
    cameras[1:, :3] += rng.normal(0, 0.01, (3, 3))
    cameras[1:, 3:] += rng.normal(0, 0.025, (3, 3))
    initial_X = X + rng.normal(0, 0.03, X.shape)
    initial_X[0, 2] = X[0, 2]  # 固定一个深度，消除尺度自由度。
    return K, cameras, initial_X, ci, pi, uv, clean


def from_pair(path):
    # 将两帧几何结果转成两相机 BA 的输入格式。
    with np.load(path) as d:
        X = d["points_c0"].copy()
        ids = np.linspace(0, len(X) - 1, min(120, len(X)), dtype=int)
        X = X[ids]
        T = d["T_c1_c0"]

        cameras = np.zeros((2, 6))
        cameras[1, :3] = cv2.Rodrigues(T[:3, :3])[0].ravel()
        cameras[1, 3:] = T[:3, 3]
        uv = np.concatenate([d["uv0"][ids], d["uv1"][ids]])

        return (d["K"].copy(), cameras, X, np.repeat([0, 1], len(X)),
                np.tile(np.arange(len(X)), 2), uv, None)


def optimize(K, cameras0, points0, ci, pi, uv, loss):
    # 固定第一台相机，并固定第一个点的 z，消除 BA 的 gauge freedom。
    ncam = len(cameras0)
    camera_variables = 6 * (ncam - 1)
    free = np.delete(np.arange(points0.size), 2)
    x0 = np.r_[cameras0[1:].ravel(), points0.ravel()[free]]

    def unpack(x):
        cameras = cameras0.copy()
        cameras[1:] = x[:camera_variables].reshape(-1, 6)
        points = points0.ravel().copy()
        points[free] = x[camera_variables:]
        return cameras, points.reshape(-1, 3)

    def predict(x):
        cameras, points = unpack(x)
        R = Rotation.from_rotvec(cameras[:, :3]).as_matrix()
        Xc = np.einsum("nij,nj->ni", R[ci], points[pi]) + cameras[ci, 3:]
        return project(K, Xc), Xc[:, 2]

    def residual(x):
        # 每条观测提供 u、v 两个像素残差。
        return (predict(x)[0] - uv).ravel()

    # 稀疏雅可比：一条观测只依赖对应相机的 6 个参数和点的 3 个坐标。
    sparsity = lil_matrix((2 * len(uv), len(x0)), dtype=int)
    point_col = {old: camera_variables + j for j, old in enumerate(free)}
    for obs, (c, pt) in enumerate(zip(ci, pi)):
        rows = slice(2 * obs, 2 * obs + 2)
        if c > 0:
            sparsity[rows, 6 * (c - 1):6 * c] = 1
        for old in range(3 * pt, 3 * pt + 3):
            if old in point_col:
                sparsity[rows, point_col[old]] = 1

    # least_squares 求非线性最小二乘；Huber 损失可降低外点影响。
    result = least_squares(
        residual, x0, jac_sparsity=sparsity.tocsr(),
        method="trf", x_scale="jac", loss=loss, f_scale=1.0
    )
    pred0 = predict(x0)[0]
    pred1 = predict(result.x)[0]
    cameras, points = unpack(result.x)

    report = {
        "success": bool(result.success),
        "message": str(result.message),
        "evaluations": int(result.nfev),
        "loss": loss,
        "before_rmse_px": float(np.sqrt(np.mean((pred0 - uv) ** 2))),
        "after_rmse_px": float(np.sqrt(np.mean((pred1 - uv) ** 2))),
        "before_median_px": float(np.median(np.linalg.norm(pred0 - uv, axis=1))),
        "after_median_px": float(np.median(np.linalg.norm(pred1 - uv, axis=1)))
    }
    return cameras, points, pred0, pred1, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", help="输入 geometry.npz；不提供则使用合成数据")
    parser.add_argument("--loss", choices=["linear", "huber"], default="huber")
    parser.add_argument("--outliers", type=float, default=0.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data = from_pair(args.pair) if args.pair else synthetic(outlier_fraction=args.outliers)
    K, cams, points, ci, pi, uv, clean = data
    c1, X1, pred0, pred1, report = optimize(K, cams, points, ci, pi, uv, args.loss)
    report["scale"] = "arbitrary" if args.pair else "synthetic metric anchor"

    if clean is not None:
        report["clean_rmse_before"] = float(np.sqrt(np.mean((pred0 - clean) ** 2)))
        report["clean_rmse_after"] = float(np.sqrt(np.mean((pred1 - clean) ** 2)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "ba.npz", K=K, cameras_before=cams, cameras_after=c1,
        points_before=points, points_after=X1,
        camera_indices=ci, point_indices=pi, observations=uv
    )
    write_ply(out / "before.ply", points)
    write_ply(out / "after.ply", X1)
    write_json(out / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()