from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .camera import intrinsics, world_to_camera

OUTPUT_KEYS = (
    "images",
    "camera_poses",
    "camera_intrinsics",
    "points_world",
    "visibility",
    "pixels",
)

def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def _build_sample(root: Path, sequence: dict) -> dict[str, np.ndarray]:
    group = next(group for group in sequence["groups"] if int(group["size"]) == 16)
    frame_ids = list(map(int, group["frame_ids"]))
    if len(frame_ids) != 16 or len(set(frame_ids)) != 16:
        raise ValueError(f"Expected 16 unique frames, got {frame_ids}")

    trajectory = _load(root / "trajectory_000.json")
    points = _load(root / "keypoints.json")["keypoints"]
    point_ids = [point["point_id"] for point in points]
    point_index = {point_id: i for i, point_id in enumerate(point_ids)}
    key_states = {
        state["key_pose_id"]: state
        for state in trajectory["states"]
        if state.get("key_pose_id") is not None
    }
    candidate_ids = trajectory["ordered_candidate_pose_ids"]

    images, camera_poses = [], []
    visibility = np.zeros((16, len(points)), dtype=bool)
    pixels = np.full((16, len(points), 2), np.nan, dtype=np.float32)

    for local_index, frame_id in enumerate(frame_ids):
        image = np.asarray(
            Image.open(root / "keyframe_pool" / "rgb" / f"{frame_id:06d}.png").convert("RGB"),
            dtype=np.uint8,
        )
        images.append(np.transpose(image, (2, 0, 1)))
        state = key_states[candidate_ids[frame_id]]
        camera_poses.append(world_to_camera(state["eye"], state["q_wxyz"]))

        labels = _load(root / "keyframe_pool" / "labels" / f"{frame_id:06d}.json")["labels"]
        for label in labels:
            point_index_value = point_index[label["point_id"]]
            if label["visible"]:
                visibility[local_index, point_index_value] = True
                pixels[local_index, point_index_value] = label["pixel"]

    images = np.stack(images)
    height, width = images.shape[2:]
    k = intrinsics(width, height, 90.0)
    return {
        "images": images,
        "camera_poses": np.asarray(camera_poses, dtype=np.float32),
        "camera_intrinsics": np.repeat(k[None], 16, axis=0),
        "points_world": np.asarray([point["position_world"] for point in points], dtype=np.float32),
        "visibility": visibility,
        "pixels": pixels,
    }

def export_scene(dataset_v4, output_dir) -> list[Path]:
    root, output = Path(dataset_v4), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sparse = _load(root / "sparse_inputs.json")
    scene_id = sparse["scene_id"]
    written = []
    for sequence in sparse["sequences"]:
        arrays = _build_sample(root, sequence)
        if tuple(arrays) != OUTPUT_KEYS:
            raise RuntimeError(f"Unexpected output keys: {tuple(arrays)}")
        target = output / f"{scene_id}_sequence_{int(sequence['sequence_id']):02d}_16f.npz"
        np.savez_compressed(target, **arrays)
        written.append(target)
    return written
