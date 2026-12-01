import argparse
from pathlib import Path

import clip
import numpy as np
import torch

from vslam.common import write_json, write_ply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--text", default="chair")
    parser.add_argument("--alternatives", nargs="+", default=["table", "wall", "floor", "monitor"])
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--clip-cache", default="checkpoints/clip")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # 读取语义点云，以及每个点对应的 CLIP 图像特征。
    with np.load(args.map) as d:
        points, features = d["points"].copy(), d["features"].copy()
        counts = d["observations"].copy()
        model_name = str(d["clip_model"])

    model, _ = clip.load(model_name, device="cpu", download_root=args.clip_cache)

    # 把查询词和备选类别编码到 CLIP 的文本特征空间。
    names = [args.text] + [x for x in args.alternatives if x != args.text]
    tokens = clip.tokenize([f"a photo of a {x}" for x in names])
    with torch.inference_mode():
        text_features = model.encode_text(tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # 归一化特征点积即余弦相似度；不是经过校准的概率。
    scores = features @ text_features.numpy().T
    selected = (
        (scores.argmax(axis=1) == 0)
        & (scores[:, 0] >= args.threshold)
        & (counts >= args.min_observations)
    )

    colors = np.full((len(points), 3), 100, dtype=np.uint8)
    colors[selected] = [255, 60, 30]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "query.ply", points, colors)
    np.savez_compressed(
        out / "scores.npz", scores=scores,
        selected=selected, names=np.array(names)
    )
    write_json(out / "report.json", {
        "query": args.text,
        "selected_points": int(selected.sum()),
        "total_points": len(points),
        "threshold": args.threshold,
        "candidates": names
    })


if __name__ == "__main__":
    main()