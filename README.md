# HSSD Generator

将已经完成渲染和可见性标注的HSSD场景导出为固定16视图训练样本。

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

- `camera_poses` 为 `T_camera_world`，即 **world-to-camera**。
- 相机前方为 `-Z`，世界竖直方向为 `+Y`。
- `pixels[..., 0]` 为水平坐标 `u`，`pixels[..., 1]` 为垂直坐标 `v`。
- 不可见点的 `pixels` 为 `NaN`。
- NPZ中的图像使用`uint8`保存；Dataset默认转换为`float32 [0,1]`。

## 导出

```bash
python scripts/export_scene.py \
  --dataset-v4 "D:/path/to/scene/dataset_v4" \
  --output outputs
```

每套V4序列只读取16帧组，不导出2/4/8帧版本。

## 读取

```python
from hssd_generator import HSSD16Dataset

dataset = HSSD16Dataset("outputs")
sample = dataset[0]
print(sample.keys())
```

如需PyTorch Tensor：

```python
dataset = HSSD16Dataset("outputs", as_torch=True)
```

`example_output/`包含场景`102344115`的一份真实16帧示例。
