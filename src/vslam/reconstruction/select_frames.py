import argparse
import csv
import shutil
from pathlib import Path

import cv2
from vslam.data.tum import read_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    image_dir = out / "input"
    image_dir.mkdir(parents=True, exist_ok=True)
    if any(image_dir.iterdir()):
        raise FileExistsError("input 目录已有图片，请换一个场景输出目录")
    records = []

    for i, (ts, rel) in enumerate(read_index(root / "rgb.txt")):
        if i % args.stride:
            continue

        image = cv2.imread(str(root / rel), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(root / rel)
        # Laplacian 方差用于粗略衡量清晰度，值越低通常越模糊。
        sharpness = cv2.Laplacian(image, cv2.CV_64F).var()
        if sharpness < args.min_sharpness:
            continue

        name = f"{i:06d}{Path(rel).suffix}"
        shutil.copy2(root / rel, image_dir / name)
        records.append(dict(name=name, timestamp=ts, original=rel, sharpness=sharpness))
        if len(records) >= args.max_frames:
            break

    if not records:
        raise RuntimeError("没有选中图像，请调整 stride 或清晰度阈值")

    # CSV 保留新文件名与原始帧的映射关系。
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"已选择 {len(records)} 张图像")


if __name__ == "__main__":
    main()
