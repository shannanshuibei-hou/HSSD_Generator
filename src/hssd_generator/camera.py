from __future__ import annotations
import numpy as np

def quaternion_wxyz_to_rotation(q_wxyz) -> np.ndarray:
    w, x, y, z = map(float, q_wxyz)
    return np.asarray([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def world_to_camera(position_world, q_world_camera_wxyz) -> np.ndarray:
    t_world_camera = np.eye(4, dtype=np.float64)
    t_world_camera[:3, :3] = quaternion_wxyz_to_rotation(q_world_camera_wxyz)
    t_world_camera[:3, 3] = np.asarray(position_world, dtype=np.float64)
    return np.linalg.inv(t_world_camera)

def intrinsics(width: int, height: int, hfov_degrees: float) -> np.ndarray:
    fx = (width / 2.0) / np.tan(np.deg2rad(hfov_degrees) / 2.0)
    return np.asarray([[fx, 0, width/2.0], [0, fx, height/2.0], [0, 0, 1]], dtype=np.float32)
