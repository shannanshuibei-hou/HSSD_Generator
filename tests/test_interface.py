import numpy as np
from hssd_generator import HSSD16Dataset
from hssd_generator.export import OUTPUT_KEYS

def test_example_interface():
    dataset = HSSD16Dataset("example_output")
    sample = dataset[0]
    assert tuple(sample) == OUTPUT_KEYS
    assert sample["images"].shape == (16, 3, 480, 640)
    assert sample["camera_poses"].shape == (16, 4, 4)
    assert sample["camera_intrinsics"].shape == (16, 3, 3)
    assert sample["points_world"].shape[1] == 3
    point_count = sample["points_world"].shape[0]
    assert sample["visibility"].shape == (16, point_count)
    assert sample["pixels"].shape == (16, point_count, 2)
    assert sample["images"].dtype == np.float32
    assert np.isfinite(sample["camera_poses"]).all()
