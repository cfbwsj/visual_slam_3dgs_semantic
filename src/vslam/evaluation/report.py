"""Create a local report from measured pipeline outputs, without network assets."""
import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from vslam.common import write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--iteration", type=int, default=7000)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    out = run / "report"
    out.mkdir(exist_ok=True)
    model = run / "3dgs"
    method = f"ours_{args.iteration}"
    metrics = read(model / "results.json")[method]
    per_view = read(model / "per_view.json")[method]
    vo = read(run / "vo/evaluation.json")
    slam = read(run / "orbslam3/evaluation.json")
    semantic = read(run / "semantic/report.json")
    fusion = read(run / "semantic_gaussians/report.json")
    alignment = read(run / "alignment.json")["report"]
    queries = {name: read(run / f"query_{name}/report.json") for name in ("monitor", "keyboard", "chair")}
    summary = dict(iterations=args.iteration, render_metrics=metrics, vo=vo, orbslam3=slam,
                   semantic=semantic, fusion=fusion, alignment=alignment, queries=queries,
                   semantic_accuracy="Not measured: no independent semantic ground-truth labels")
    write_json(out / "summary.json", summary)

    test = model / "test" / method
    names = sorted(p.name for p in (test / "renders").glob("*.png"))
    # Fixed evenly spaced views, not a hand-picked best subset.
    chosen = [names[i] for i in np.linspace(0, len(names) - 1, min(4, len(names)), dtype=int)]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 3 * len(chosen)), squeeze=False, layout="constrained")
    for row, name in enumerate(chosen):
        gt = np.array(Image.open(test / "gt" / name).convert("RGB"))
        pred = np.array(Image.open(test / "renders" / name).convert("RGB"))
        error = np.abs(pred.astype(float) - gt.astype(float)).mean(2) / 255
        axes[row, 0].imshow(gt)
        axes[row, 1].imshow(pred)
        heat = axes[row, 2].imshow(error, vmin=0, vmax=0.25, cmap="magma")
        axes[row, 0].set_title(f"Held-out RGB · {name}")
        axes[row, 1].set_title(f"3DGS · PSNR {per_view['PSNR'][name]:.2f} dB")
        axes[row, 2].set_title("Mean absolute RGB error")
        for ax in axes[row]:
            ax.axis("off")
    fig.colorbar(heat, ax=axes[:, 2], fraction=0.02, label="Error (0–1)")
    fig.savefig(out / "reconstruction.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for label, directory, color in (("RGB-D VO", "vo", "#e87924"), ("ORB-SLAM3", "orbslam3", "#0891b2")):
        with np.load(run / directory / "evaluation.npz") as data:
            t = data["timestamps"] - data["timestamps"][0]
            axes[0].plot(t, data["errors"] * 100, label=label, color=color)
            xyz, truth = data["aligned"], data["groundtruth"]
            axes[1].plot(xyz[:, 0], xyz[:, 1], label=label, color=color, linewidth=1)
    axes[1].plot(truth[:, 0], truth[:, 1], label="Ground truth", color="#334155", linewidth=1)
    axes[0].set(xlabel="Time (s)", ylabel="Position error (cm)", title="Absolute trajectory error after SE(3) alignment")
    axes[1].set(xlabel="x (m)", ylabel="y (m)", title="XY trajectory projection")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    axes[1].set_aspect("equal", adjustable="datalim")
    fig.savefig(out / "trajectories.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
    for row, name in enumerate(queries):
        for col, view in enumerate((0, 3, 7)):
            axes[row, col].imshow(Image.open(run / f"query_{name}/highlight_{view}.png"))
            axes[row, col].set_title(f'Query "{name}" · camera {view}')
            axes[row, col].axis("off")
    fig.savefig(out / "semantic_queries.png", dpi=150)
    plt.close(fig)

    preview = sorted((run / "semantic/previews").glob("*.png"))[0]
    shutil.copy2(preview, out / "sam_regions.png")
    records = read(run / "query_monitor/original_frames/frames.json")
    source_paths = []
    for record in records:
        exact = run / "scene/images" / record["image_name"]
        sources = [exact] if exact.is_file() else list(exact.parent.glob(exact.name + ".*"))
        if len(sources) != 1:
            raise ValueError(f"Cannot resolve source image: {record['image_name']}")
        source_paths.append(sources[0])
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    first = Image.open(run / "query_monitor/original_frames" / records[0]["file"])
    w, h = (int(np.ceil(n / 2) * 2) for n in first.size)
    video = None
    if shutil.which("ffmpeg"):
        video = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{3*w}x{h+40}", "-r", "3", "-i", "-", "-an", "-vf", "fps=24",
            "-c:v", "libx264", "-threads", "4", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out / "walkthrough.mp4")], stdin=subprocess.PIPE)
    for i, record in enumerate(records):
        paths = [source_paths[i], run / "query_monitor/original_frames" / record["file"],
                 run / "query_monitor/highlight_frames" / record["file"]]
        canvas = Image.new("RGB", (3*w, h+40), "#101827")
        draw = ImageDraw.Draw(canvas)
        for col, (path, title) in enumerate(zip(paths, ("Input RGB", "3DGS reconstruction", 'Query: "monitor"'))):
            canvas.paste(ImageOps.pad(Image.open(path).convert("RGB"), (w, h)), (col*w, 40))
            draw.text((col*w+10, 10), title, fill="white", font=font)
        if i == 0:
            canvas.save(out / "overview.png")
        if video:
            video.stdin.write(canvas.tobytes())
    if video:
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Video encoding failed")

    rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{q['selected_points']:,}</td><td>{len(q['objects'])}</td></tr>" for name, q in queries.items())
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Visual SLAM · 3DGS · 语义检索验收</title>
<style>body{{margin:0;background:#0c1320;color:#e5edf6;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:42px 24px}}h1{{font-size:36px;line-height:1.25}}h2{{margin-top:42px}}p{{color:#b9c8d9}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px}}.card{{padding:20px;background:#182336;border-radius:12px}}.value{{display:block;font-size:30px;color:#5eead4}}img,video{{width:100%;border-radius:10px;background:#fff}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #334155}}a{{color:#67e8f9}}small{{color:#9cacc2}}</style>
<main><small>本机真实运行 · TUM freiburg1_xyz · {args.iteration:,} 次训练</small>
<h1>从 RGB-D 轨迹到可检索的 Gaussian 场景</h1>
<p>输入序列 798 RGB / 798 深度帧；792 对关联帧。重建取覆盖全序列的 80 个视角，70 个训练视角与 10 个留出视角。以下数值来自本次运行产物。</p>
<div class="cards"><div class="card">ORB-SLAM3 ATE<span class="value">{slam['ate_rmse_m']*100:.2f} cm</span></div><div class="card">留出视角 PSNR<span class="value">{metrics['PSNR']:.2f} dB</span></div><div class="card">留出视角 SSIM<span class="value">{metrics['SSIM']:.3f}</span></div><div class="card">留出视角 LPIPS<span class="value">{metrics['LPIPS']:.3f}</span></div></div>
<h2>重建与文本检索</h2><p>原始 RGB、真实 3DGS 光栅化和 monitor 查询高亮使用相同相机位姿。视频沿 80 个采样相机顺序播放，包含训练和留出视角；不是独立测试集视频。</p>
<video controls loop preload="metadata" poster="overview.png" src="walkthrough.mp4"></video>
<h2>留出视角效果</h2><p>从 10 个留出视角按固定等间隔取 4 张展示，不按图像质量挑选。误差图共享色标，超过 0.25 的误差饱和显示。完整逐视角指标见模型目录 per_view.json。</p><img src="reconstruction.png">
<h2>定位精度</h2><p>自写 VO ATE RMSE {vo['ate_rmse_m']*100:.2f} cm；ORB-SLAM3 {slam['ate_rmse_m']*100:.2f} cm。评价使用 {slam['associated_poses']} 个时间关联位姿，只做 SE(3) 对齐，不调整尺度。COLMAP 与最终 SLAM 的坐标对齐：{alignment['inliers']}/{alignment['pairs']} 内点，残差 {alignment['inlier_rmse']*1000:.2f} mm；该残差不是独立 ATE。</p><img src="trajectories.png">
<h2>语义融合与查询</h2><p>SAM+CLIP 融合 {semantic['fused_frames']} 帧，得到 {semantic['voxels']:,} 个语义体素；{fusion['matched_gaussians']:,}/{fusion['total_gaussians']:,} 个 Gaussian 获得语义特征（{fusion['coverage']:.1%}）。覆盖率不是识别准确率；以下只提供定性结果。</p>
<table><thead><tr><th>查询</th><th>选中 Gaussian 中心</th><th>空间连通区域</th></tr></thead><tbody>{rows}</tbody></table><img src="semantic_queries.png">
<details><summary>SAM 区域示例</summary><p>颜色区分自动分割区域，不代表语义类别。</p><img src="sam_regions.png"></details>
<h2>边界与后续改进</h2><p>当前为单个室内序列上的完整流程验证。尚无独立语义人工标注，因此没有语义准确率/IoU。RGB-D 建图采用零畸变近似；近邻传播没有显式遮挡约束，边界可能串色、漏选。建议下一步增加多场景测试、独立语义标注、可见性过滤，并比较更长训练预算。</p>
<p><a href="summary.json">下载完整指标 JSON</a> · <a href="walkthrough.mp4">下载视频</a></p></main></html>'''
    (out / "index.html").write_text(document, encoding="utf-8")
    print(f"Report: {out / 'index.html'}")


if __name__ == "__main__":
    main()
