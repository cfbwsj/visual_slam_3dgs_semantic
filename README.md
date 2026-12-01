# Visual SLAM + 3DGS + Semantic Mapping

从两帧几何、RGB-D 视觉里程计，到 ORB-SLAM3 基线、Bundle Adjustment、COLMAP/3DGS 重建与语义点云（CLIP + SAM）的增量实现。

> 分阶段的算法说明、源码讲解、运行命令与验收标准见 **[docs/实施手册.md](docs/实施手册.md)**。
> 本 README 面向一台**全新的云服务器**，只给出拉取项目、拉取数据集、配置环境并跑通最小流程的完整终端命令。

## 环境要求

- Linux（Ubuntu 20.04 / 22.04 / 24.04）
- Python 3.10（3.11 / 3.12 亦可，核心阶段均可运行）
- 8 GB 以上内存；3DGS 与语义阶段需要 NVIDIA GPU + CUDA 11.8（可选）

## 1. 拉取项目

```bash
cd ~
# HTTPS（公开仓库可直接用；私有仓库需配置 Personal Access Token）
git clone https://github.com/cfbwsj/visual_slam_3dgs_semantic.git
cd visual_slam_3dgs_semantic

# 或使用 SSH（需先在 GitHub 配置 SSH key）：
# git clone git@github.com:cfbwsj/visual_slam_3dgs_semantic.git
```

## 2. 拉取数据集（TUM RGB-D freiburg1_xyz）

```bash
mkdir -p data/raw/tum
cd data/raw/tum

# 约 448 MB；解压后目录为 rgbd_dataset_freiburg1_xyz/
wget https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
tar -xzf rgbd_dataset_freiburg1_xyz.tgz

cd -
```

解压后目录结构与 `configs/vo_rgbd.yaml`、`configs/tum_fr1.yaml` 中的 `dataset.root` 一致：

```text
data/raw/tum/rgbd_dataset_freiburg1_xyz/
├── rgb.txt          # RGB 时间戳索引
├── depth.txt        # 深度时间戳索引
├── groundtruth.txt  # 真实轨迹（T_wc）
├── rgb/
└── depth/
```

## 3. 配置 Python 环境

```bash
# 安装 Python 3.10 与基础工具（已有可跳过）
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3-pip git wget build-essential

cd ~/visual_slam_3dgs_semantic

# 创建并激活虚拟环境
python3.10 -m venv .venv
source .venv/bin/activate

# 安装项目依赖（numpy / opencv / PyYAML / scipy / matplotlib / pytest）
python -m pip install --upgrade pip
python -m pip install -r requirements-stage02.txt
python -m pip install -e .
```

> 若使用 `uv` 创建环境，可替换为：
> `uv venv --python 3.10 .venv && source .venv/bin/activate && uv pip install --python .venv/bin/python -r requirements-stage02.txt -e .`

## 4. 跑通最小流程（自写 RGB-D VO）

```bash
source .venv/bin/activate

# 单元测试
python -m pytest tests/ -q

# 生成 RGB 与深度的时间关联
python -m vslam.data.association \
  --root data/raw/tum/rgbd_dataset_freiburg1_xyz \
  --out data/processed/tum_fr1/associations.txt

# 先跑 10 帧验证环境
python -m vslam.cli.run_vo --config configs/vo_rgbd.yaml \
  --associations data/processed/tum_fr1/associations.txt \
  --max-frames 10 --out outputs/stage02/vo_10

# 跑完整序列并绘制轨迹
python -m vslam.cli.run_vo --config configs/vo_rgbd.yaml \
  --associations data/processed/tum_fr1/associations.txt \
  --max-frames 0 --out outputs/stage02/vo_full

python -m vslam.evaluation.plot_trajectory \
  --trajectory outputs/stage02/vo_full/trajectory_tum.txt \
  --out outputs/stage02/vo_full/trajectory.png
```

输出位于 `outputs/stage02/vo_full/`：`trajectory_tum.txt`（TUM 轨迹）、`trajectory.png`（轨迹图）、`tracking.csv`（逐帧匹配数/内点/重投影误差）、`report.json`（覆盖率）。

## 5. 可选组件

以下组件按需安装，完整命令与参数说明见 [docs/实施手册.md](docs/实施手册.md) 对应章节。

### 5.1 ORB-SLAM3 基线（第 4 节）

```bash
sudo apt install -y cmake pkg-config libopencv-dev libeigen3-dev \
  libglew-dev libgl1-mesa-dev libegl1-mesa-dev libx11-dev \
  libjpeg-dev libpng-dev libepoxy-dev

git clone --recursive --branch v0.6 \
  https://github.com/stevenlovegrove/Pangolin.git third_party/Pangolin
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git third_party/ORB_SLAM3

bash scripts/build_orbslam3.sh
bash scripts/run_orbslam3.sh
```

### 5.2 COLMAP（第 6 节）

```bash
sudo apt install -y colmap
```

### 5.3 3DGS（第 6 节，需 CUDA 11.8）

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git \
  third_party/gaussian-splatting
# PyTorch 2.5.1 cu118 与 CUDA 扩展编译见 docs/实施手册.md 6.4
```

### 5.4 语义点云 SAM + CLIP（第 7 节）

```bash
git clone https://github.com/facebookresearch/segment-anything.git third_party/segment-anything
git clone https://github.com/openai/CLIP.git third_party/CLIP
# 依赖安装与 SAM 权重下载见 docs/实施手册.md 7.1
```
