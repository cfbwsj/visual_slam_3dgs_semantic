# 公开结果与图表来源

本目录保存 2026-12-02 在 TUM `freiburg1_xyz` 上运行的数值快照。原始模型、数据集和完整运行目录没有提交到 Git。

| 文件 | 内容 |
|---|---|
| [tum_fr1_xyz.json](tum_fr1_xyz.json) | 环境、源码版本、协议、轨迹/重建/语义指标和解释边界 |
| [per_view.csv](per_view.csv) | 全部 10 个留出视角，两份训练快照的三个渲染指标及原始时间戳 |
| [source_hashes.json](source_hashes.json) | 原始运行报告的 SHA256，路径相对本地运行目录 |

图表在 [../assets/](../assets/)，由 [export_public_results.py](../../scripts/export_public_results.py) 生成。数据源为 `outputs/full_run/`、`outputs/setup/` 与 `configs/source_versions.json`。导出器复制已完成的展示图和视频，并从数值报告重绘精度图与最差/最好视角对照；不会发布权重、原始 RGB-D 数据或完整特征矩阵。

在已保留本次原始产物的仓库根目录运行：

```bash
source .venv/bin/activate
MPLCONFIGDIR=.local/matplotlib python scripts/export_public_results.py \
  --run outputs/full_run --out docs
```

该脚本用于本次已完成的 TUM 运行，要求两个快照均已进行离线评价，且已有最终 `validation.json`。普通新运行的全流程入口默认只离线评价最终快照；如需同类比较，先为 3,000 次快照运行官方 `render.py`，再运行 `metrics.py`。新实验应导出到新目录并核对协议，不要直接覆盖本次实验的证据。

示例（已完成新的 7,000 次训练，且保存了 3,000 次 PLY）：

```bash
source scripts/env.sh
MODEL_DIR=$(realpath outputs/reproduce_01/3dgs)
(cd third_party/gaussian-splatting && \
  python render.py -m "$MODEL_DIR" --iteration 3000 && \
  python metrics.py -m "$MODEL_DIR")
```

`validation.json` 中的测试数量与验收时间属于原运行记录，不能拿来证明另一次实验通过。复查应结合当前实际测试输出、阶段报告与日志。

![全部留出视角指标](../assets/rendering_metrics.png)

数据图像与派生展示来自 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，由 J. Sturm、N. Engelhard、F. Endres、W. Burgard、D. Cremers 等提供，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。展示进行了缩放、重建、着色及拼图，未修改原始指标。引用论文：*A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012。
