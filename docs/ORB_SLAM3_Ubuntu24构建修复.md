# ORB-SLAM3 在本机的构建修复

本记录对应 Ubuntu 24.04、GCC 13.3、CMake 3.28.3、C++ OpenCV 4.6.0。

- Pangolin v0.6 commit：`dd801d244db3a8e27b7fe8020cd751404aa818fd`
- ORB-SLAM3 commit：`4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4`

## 已定位的问题与处理

1. `image_io_jpg.cpp` 使用 `uint8_t` 却未直接包含 `<cstdint>`。保留此前已添加的头文件。
2. `include/pangolin/log/packetstream_tags.h` 使用 `uint32_t` 却未直接包含 `<cstdint>`。补充头文件，消除日志模块的连带类型错误。
3. Pangolin v0.6 的 FFmpeg 驱动使用 `av_register_all`、`AVStream::codec` 等本机 FFmpeg 已不再提供的接口。构建中设置 `BUILD_PANGOLIN_FFMPEG=OFF`，保留 Pangolin GUI。TUM RGB-D 图像通过 OpenCV 读取，因此不依赖这个视频驱动。
4. 首次完整运行 `rgbd_tum` 时，初始化建图后立即 `double free or corruption (out)`，退出码 134，轨迹文件未生成。gdb 回溯落在 `Optimizer::PoseOptimization()` 的 `g2o::SparseOptimizer` 析构 → `g2o::HyperGraph::clear()`。原因是主库用 `-march=native` 编译（本机 AVX2 → Eigen 最大对齐 32 字节），而自带 g2o 在 `Thirdparty/g2o/CMakeLists.txt` 中启用 `-DEIGEN_DONT_ALIGN_STATICALLY`，两边对 g2o/Eigen 类型布局约定不一致，析构时破坏堆。处理：从主库、g2o、DBoW2 三处 `CMakeLists.txt` 去掉 `-march=native`（保留 `-O3`），完整重编。修复后完整跑完 792 帧，`CameraTrajectory.txt` 792 行、`KeyFrameTrajectory.txt` 69 行。

`scripts/build_orbslam3.sh` 另外关闭依赖的示例/工具/测试程序构建，并指定 `rgbd_tum` 目标。没有关闭编译器错误检查，也没有改变 SLAM 算法。`BUILD_JOBS` 可控制编译并发，默认 2。

## 增量重建

在项目根目录运行：

```bash
set -o pipefail
bash scripts/build_orbslam3.sh 2>&1 | tee outputs/build/orbslam3.log
```

如果内存紧张：

```bash
BUILD_JOBS=1 bash scripts/build_orbslam3.sh
```

请保留 `build` 目录，以复用已经成功的编译结果。

## 新机器复现补丁

Pangolin 的两个头文件修改保存在 `docs/patches/pangolin-v0.6-gcc13.patch`；ORB-SLAM3 去除 `-march=native` 的构建修改保存在 `docs/patches/orbslam3-no-march-native.patch`。仅在重新克隆、尚未修改的上述版本上执行：

```bash
git -C third_party/Pangolin apply --check ../../docs/patches/pangolin-v0.6-gcc13.patch
git -C third_party/Pangolin apply ../../docs/patches/pangolin-v0.6-gcc13.patch

git -C third_party/ORB_SLAM3 apply --check ../../docs/patches/orbslam3-no-march-native.patch
git -C third_party/ORB_SLAM3 apply ../../docs/patches/orbslam3-no-march-native.patch
```

当前工作目录已经包含补丁，不要重复应用。第三方仓库通常被根项目忽略，因此应保留这些补丁和构建脚本。

## 日志

本次修复已验证：

- `bash scripts/build_orbslam3.sh` 返回 0，日志末尾为 `[100%] Built target rgbd_tum`。
- `Examples/RGB-D/rgbd_tum` 已生成，主库 `lib/libORB_SLAM3.so` 链接成功。
- 按运行脚本设置库路径后，`ldd` 没有 `not found`。
- 无参数启动程序能打印正确用法，并返回预期的参数错误码 1。
- 去除 `-march=native` 并重编后，完整跑完 fr1_xyz 的 792 帧：`CameraTrajectory.txt` 792 行、`KeyFrameTrajectory.txt` 69 行，文件位置与手册 4.3 一致。
- 程序在保存完两个轨迹文件后的退出阶段，`Viewer::Run()` 线程仍可能段错误（退出码 139）。这是可视化线程的关闭竞态，发生在轨迹写盘之后，不影响轨迹文件；做批量评价时可考虑关闭 viewer。轨迹精度尚未用 evo 评价。

本次修复的构建输出位于 `outputs/build/orbslam3_fix.log` 和 `outputs/build/orbslam3_no_native.log`，完整运行日志为 `outputs/build/run_orbslam3_after_fix.log`，动态库检查和入口输出分别保存为 `rgbd_tum_ldd.log`、`rgbd_tum_usage.log`。最终运行仍使用：

```bash
bash scripts/run_orbslam3.sh
```

可视化运行需要可用的显示服务及 OpenGL 环境。
