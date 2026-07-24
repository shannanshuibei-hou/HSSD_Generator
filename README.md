# HSSD Generator

从原始 HSSD 场景资产生成固定 16 视图的稀疏空间推理训练样本。

完整流程：

```text
raw HSSD
  -> prepare_scene.py
     -> objects.json
     -> keypoints_candidates.json
     -> assembled_scene.glb
  -> generate_habitat.py
     -> navmesh、候选相机位姿、可见性、16 个正式关键帧
  -> export_scene.py
     -> 固定 N=16 的 NPZ
```

## 输出接口

```text
images              [16, 3, H, W]
camera_poses        [16, 4, 4]
camera_intrinsics   [16, 3, 3]
points_world        [P, 3]
visibility          [16, P]
pixels              [16, P, 2]
```

约定：

- `camera_poses` 是 `T_camera_world`，即 world-to-camera 外参。
- Habitat 相机前方是 `-Z`，世界竖直方向是 `+Y`。
- `pixels[..., 0]` 是水平坐标 `u`，`pixels[..., 1]` 是垂直坐标 `v`。
- 不可见点的像素坐标为 `NaN`。
- NPZ 图像以 `uint8` 保存；`HSSD16Dataset` 读取时转换为 `[0, 1]` 的 `float32`。

## 安装

建议在 Linux 服务器的独立 Conda 环境中安装与服务器 CUDA 驱动兼容的
Habitat-Sim，然后安装本项目：

```bash
cd HSSD_Generator
python -m pip install -e .
python -c "import habitat_sim; print('habitat_sim import passed')"
```

`habitat_sim` 不包含在 `pip install -e .` 中，因为其安装方式取决于
CUDA、驱动、Conda channel 和是否启用 headless 渲染。

## 单场景验收

先复制并修改配置：

```bash
cp pipeline/config.example.json config.server.json
```

运行一个场景：

```bash
python scripts/run_dataset.py \
  --source-root /path/to/raw/HSSD \
  --output-root /vePFS-H20/datasets/Sparse_SR/HSSD \
  --config config.server.json \
  --scene-ids 102344115 \
  --gpu-devices 0
```

成功条件：

- `<output>/<scene_id>/objects.json` 存在；
- `<output>/<scene_id>/keypoints_candidates.json` 存在；
- `<output>/<scene_id>/dataset_v4/audit/validation_report.json` 的状态通过；
- `<output>/npz_16f/<scene_id>_sequence_00_16f.npz` 存在；
- `<output>/<scene_id>/pipeline_status.json` 的 `status` 为 `passed`。

失败时按场景查看：

```text
<output>/<scene_id>/logs/01_prepare.log
<output>/<scene_id>/logs/02_habitat.log
<output>/<scene_id>/logs/03_export.log
```

## 全场景与多 GPU

单场景通过后再运行全部可发现的 `*.scene_instance.json`：

```bash
python scripts/run_dataset.py \
  --source-root /path/to/raw/HSSD \
  --output-root /vePFS-H20/datasets/Sparse_SR/HSSD \
  --config config.server.json \
  --scene-ids all \
  --gpu-devices 0 1 2 3 \
  --resume
```

每个 GPU 对应一个长期 worker，同一 GPU 同时只运行一个场景。`--resume`
会复用已通过的前置文件、Habitat 验收结果和 NPZ，不会仅凭空目录判断成功。
全量汇总写入 `<output>/dataset_run_summary.json`。

## 分步骤运行

只生成前置对象和候选点：

```bash
python pipeline/prepare_scene.py \
  --source-root /path/to/raw/HSSD \
  --output-root /vePFS-H20/datasets/Sparse_SR/HSSD \
  --scene-id 102344115
```

只运行 Habitat：

```bash
python pipeline/generate_habitat.py --config resolved_config.json
```

只导出固定 16 帧接口：

```bash
python scripts/export_scene.py \
  --dataset-v4 /path/to/scene/dataset_v4 \
  --output /path/to/npz_16f
```

## Dataloader

```python
from hssd_generator import HSSD16Dataset

dataset = HSSD16Dataset("/path/to/npz_16f", as_torch=True)
sample = dataset[0]
```

`example_output/` 包含场景 `102344115` 的一份真实 16 帧接口示例。
