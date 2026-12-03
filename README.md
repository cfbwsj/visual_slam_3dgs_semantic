# Visual SLAM · 3D Gaussian Splatting · Semantic Mapping

**从 RGB-D 图像到相机轨迹、可渲染的三维场景，再到用文字查找场景中的物体。**

本项目将自写视觉几何/RGB-D 里程计、ORB-SLAM3、COLMAP、官方 3D Gaussian Splatting（3DGS）以及 SAM + CLIP 接成可复现的离线流程。适合学习视觉 SLAM、验证跨坐标系语义融合，以及搭建可解释的三维检索原型。

![输入 RGB、3DGS 重建与 monitor 文本查询高亮](docs/assets/overview.png)

*真实 TUM fr1_xyz 数据。左：输入 RGB；中：7,000 次训练后的 Gaussian 渲染；右：文本 `monitor` 命中的 Gaussian 高亮。红色表示查询选择，不是人工标注。*

[完整结果分析](docs/结果分析.md) · [环境与运行指南](docs/本机运行与验收.md) · [算法实施手册](docs/实施手册.md) · [26.67 秒演示视频](docs/assets/walkthrough.mp4) · [可核对的指标 JSON](docs/results/tum_fr1_xyz.json)

## 项目做了什么

| 模块 | 实现与作用 | 主要输出 |
|---|---|---|
| 两帧几何与 BA | 特征匹配、位姿恢复、三角化、鲁棒重投影优化；独立教学分支 | 匹配图、稀疏点、重投影误差 |
| RGB-D VO | 自写视觉里程计，作为简单基线 | TUM 格式轨迹、跟踪记录 |
| ORB-SLAM3 | 接入上游 RGB-D SLAM，修复本机编译兼容性并支持无窗口运行 | 轨迹、与真值对齐后的 ATE |
| COLMAP + 3DGS | 相机标定/稀疏重建、Gaussian 训练、留出视角渲染 | 模型 PLY、PSNR / SSIM / LPIPS |
| SAM + CLIP | 图像区域分割与视觉语言特征，结合 RGB-D 和轨迹融合 | 米制语义体素地图 |
| 语义 Gaussian | SE(3)/Sim(3) 对齐、质量加权近邻传播、文本查询 | 语义特征、连通区域位置、高亮 PLY/图像 |
| 评价与展示 | 逐阶段校验、真实轨迹评价、静态图表和视频 | JSON、HTML 报告、MP4 |

当前采用**离线模块组合与后处理语义关联**。相机追踪、Gaussian 训练、语义融合分别运行；尚未实现在线联合优化、可微语义训练或实时语义 SLAM。自写 VO 未实现回环，独立两帧 BA 也未接入 VO 后端。

## 数据如何流动

```mermaid
flowchart TD
    A["TUM RGB-D + 时间戳"] --> B["关联与数据检查"]
    B --> C["自写 RGB-D VO / ORB-SLAM3"]
    C --> D["轨迹与 ATE 评价"]
    B --> E["SAM 区域 + CLIP 特征 + 深度"]
    C --> E
    E --> F["米制语义体素地图"]
    A --> G["RGB 选帧 → COLMAP"]
    G --> H["3DGS 训练与留出视角评估"]
    G --> I["相机对应 → Sim(3) 对齐"]
    C --> I
    H --> J["Gaussian 中心到语义地图的近邻关联"]
    I --> J
    F --> J
    J --> K["文本查询 → 三维定位 → Gaussian 高亮"]
    D --> L["指标 / 图表 / HTML / 视频"]
    H --> L
    K --> L
    B --> M["两帧几何 + BA：独立验证分支"]
```

## 实际效果

2026-12-02 在 **Ubuntu 24.04 / RTX 4090 D 24 GB / CUDA 11.8 / PyTorch 2.5.1 cu118** 上完成真实数据流程。使用 TUM `freiburg1_xyz`：798 张 RGB、798 张深度图，关联得到 792 对；选 80 张 RGB 做 COLMAP，3DGS 外观训练 70 张、留出评价 10 张；语义建图使用覆盖全序列的 53 帧。

| 评价项 | 实测结果 | 含义与边界 |
|---|---:|---|
| 自写 VO ATE RMSE | 5.54 cm | 与 ORB 使用相同 790 个可关联真值的位姿 |
| ORB-SLAM3 ATE RMSE | **1.096 cm** | SE(3) 刚性对齐，无尺度校正/误差点剔除 |
| COLMAP 注册 / 坐标对齐 | 80/80；6.29 mm | 后者是拟合残差，不是独立定位精度 |
| 3DGS，7,000 次 | **24.28 dB / 0.867 / 0.124** | 依次为 PSNR ↑ / SSIM ↑ / LPIPS ↓，10 视角均值 |
| 最差留出视角 PSNR | **11.73 dB** | 存在明显空洞和模糊，不能只看平均值 |
| 语义特征覆盖率 | **50.38%** | 124,906 / 247,944 个 Gaussian；不是准确率 |
| 工程验证 | 25 项 CPU 测试通过 | 另完成真实模型推理、训练、渲染和产物检查 |

**轨迹结果较好，重建效果不均匀，语义检索目前属于定性原型。** 仅验证一个序列，没有独立语义标注，也没有跨场景或多次重复实验。

### 轨迹精度

![VO 与 ORB-SLAM3 的逐位姿误差、RMSE、中位数和最大误差](docs/assets/trajectory_accuracy.png)

在本次运行和相同评价协议下，ORB-SLAM3 的 ATE RMSE 比简单 VO 低约 80.2%。这反映两套系统在此序列的差异，不是本项目新算法相对 ORB-SLAM3 的提升。

### 渲染质量：展示全部留出视角

![3,000 与 7,000 次训练快照在全部 10 个留出视角的指标](docs/assets/rendering_metrics.png)

7,000 次相对 3,000 次快照，平均 LPIPS 改善，但平均 PSNR/SSIM 略降；`000080.png` 的 PSNR 从 16.02 降到 11.73 dB。以下同时展示最差与最好视角，选择规则为 7,000 次模型的逐视角 PSNR。

![最差和最好视角的原图、3,000 次与 7,000 次重建](docs/assets/reconstruction_cases.png)

这是**同一训练过程的两个快照**，并非独立训练预算实验。COLMAP 位姿和稀疏初始化使用全部 80 张图，3DGS 外观损失使用其中 70 张；因此上述结果属于已知相机/场景几何条件下的留出视角渲染评价，不能解读为完全未见图像参与的端到端重建测试。完整数值见 [逐视角 CSV](docs/results/per_view.csv)。

### 文字查询与三维高亮

![monitor、keyboard、chair 在三个视角的真实查询结果](docs/assets/semantic_queries.png)

`monitor` / `keyboard` / `chair` 分别选中 16,305 / 10,359 / 85 个 Gaussian 中心。显示器和键盘具有可辨识响应，但有边界扩散和内部缺失；椅子的响应很少。计数不是物体数量，CLIP 相似度不是校准概率，连通区域也不等于真实实例。当前没有可报告的真实语义 precision / recall / IoU。

## 快速开始

以下命令在仓库根目录执行。完整 GPU 流程需要额外的第三方源码、CUDA 扩展及模型权重；CPU 最小流程可先独立验证。

### 1. 安装核心环境并下载数据

```bash
git clone https://github.com/cfbwsj/visual_slam_3dgs_semantic.git
cd visual_slam_3dgs_semantic

# 使用 Python 3.10～3.12；本次验证版本为 3.12.3。
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-fusion.txt -e .
python -m pytest tests/ -q

# 需 curl；支持续传并校验归档 SHA256。
bash scripts/download_data.sh
```

### 2. CPU 最小流程

```bash
python -m vslam.data.association \
  --root data/raw/tum/rgbd_dataset_freiburg1_xyz \
  --out data/processed/tum_fr1/associations.txt
python -m vslam.cli.run_vo --config configs/vo_rgbd.yaml \
  --associations data/processed/tum_fr1/associations.txt \
  --max-frames 0 --out outputs/vo_example
python -m vslam.evaluation.evaluate_trajectory \
  --trajectory outputs/vo_example/trajectory_tum.txt \
  --groundtruth data/raw/tum/rgbd_dataset_freiburg1_xyz/groundtruth.txt \
  --out outputs/vo_example

# 无需数据集/大模型的合成语义融合演示，独立检查接口与坐标约定。
python -m vslam.semantic.demo --out outputs/synthetic_example
```

### 3. GPU 完整流程

先按 [环境与运行指南](docs/本机运行与验收.md#从新机器准备完整-gpu-环境) 准备 CUDA 11.8、GCC 11、uv、COLMAP、五个第三方源码仓库和 SAM/CLIP 权重，再执行：

```bash
bash scripts/setup_gpu.sh
source scripts/env.sh
bash scripts/build_orbslam3.sh

# 每次使用新的输出目录。默认 4 线程，BUILD_JOBS 只允许 1～8。
bash scripts/run_pipeline.sh outputs/reproduce_01 7000
python3 -m http.server 8765 --bind 127.0.0.1 \
  --directory outputs/reproduce_01/report
```

浏览器访问 `http://127.0.0.1:8765/`，查看本次运行的报告、图像和视频。完整产物位于指定的运行目录，日志为 `pipeline.log`。首次安装与运行会下载数据、预训练模型和评估权重，请预留相应磁盘空间与网络访问。

## 目录与复现资料

```text
configs/                相机参数、VO 配置、三方源码版本
src/vslam/              数据、几何、VO、优化、重建、语义与评价模块
scripts/                安装、构建、下载、全流程及公开图表导出入口
tests/                  CPU 单元与合成流程测试
docs/assets/            README 使用的真实结果图表与演示视频
docs/results/           数值快照、全部留出视角指标、来源文件哈希
```

- [结果分析](docs/结果分析.md)：评价协议、优势、失败案例、性能限制和优化优先级。
- [本机运行与验收](docs/本机运行与验收.md)：安装、已修复问题、版本与实际运行记录。
- [实施手册](docs/实施手册.md)：逐阶段原理、接口、命令和历史验证记录。
- [图表与数据说明](docs/results/README.md)：如何从本地原始产物重新导出公开资料。

`data/`、`outputs/`、`checkpoints/`、`third_party/`、`.venv/`、`.local/` 不纳入 Git；仓库展示图表是单独导出的轻量结果。运行数据与模型需按指南自行生成。后续重点是定位异常重建视角、补充独立语义评价、加入可见性约束及压缩语义特征。

## 数据与上游项目

感谢 [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)、[COLMAP](https://github.com/colmap/colmap)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)、[SAM](https://github.com/facebookresearch/segment-anything)、[CLIP](https://github.com/openai/CLIP) 和 [Pangolin](https://github.com/stevenlovegrove/Pangolin)。相应核心算法和预训练权重来自上游，本仓库提供流程集成、自写基础模块、坐标对齐、语义传播与评价工具；使用时请遵守各自许可证。

图像与演示基于 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，由 J. Sturm、N. Engelhard、F. Endres、W. Burgard、D. Cremers 等提供，数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。展示内容经过缩放、重建渲染、着色和拼图。数据集参考：*A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012。
