"""Prepare object metadata and surface keypoint candidates from raw HSSD assets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import trimesh


EXCLUDED_CATEGORIES = {
    "wall",
    "floor",
    "ceiling",
    "door",
    "doorway",
    "window",
    "decoration",
    "unknown",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def quaternion_wxyz_matrix(value) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if norm == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )


def instance_transform(instance: dict) -> np.ndarray:
    transform = quaternion_wxyz_matrix(instance.get("rotation", [1, 0, 0, 0]))
    scale = np.asarray(instance.get("non_uniform_scale", [1, 1, 1]), dtype=np.float64)
    transform[:3, :3] = transform[:3, :3] @ np.diag(scale)
    transform[:3, 3] = np.asarray(instance.get("translation", [0, 0, 0]), dtype=np.float64)
    return transform


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            geometry.copy()
            for geometry in loaded.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]
        if not meshes:
            raise ValueError(f"no triangle geometry in {path}")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"unsupported geometry in {path}")
    return loaded


def index_object_configs(source_root: Path) -> dict[str, Path]:
    suffix = ".object_config.json"
    result = {}
    duplicates = set()
    for path in (source_root / "objects").rglob(f"*{suffix}"):
        handle = path.name[: -len(suffix)]
        if handle in result:
            duplicates.add(handle)
        else:
            result[handle] = path
    if duplicates:
        raise ValueError(f"duplicate object template handles: {sorted(duplicates)[:10]}")
    return result


def prepare_scene(
    source_root: Path,
    output_root: Path,
    scene_id: str,
    seed: int,
    candidates_per_object: int,
    minimum_extent_m: float,
    minimum_surface_area_m2: float,
) -> dict:
    scene_path = source_root / "scenes" / f"{scene_id}.scene_instance.json"
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    lexicon_path = source_root / "semantics" / "hssd-hab_semantic_lexicon.json"
    scene = read_json(scene_path)
    lexicon = read_json(lexicon_path)
    semantic_names = {int(item["id"]): item["name"] for item in lexicon["classes"]}
    object_configs = index_object_configs(source_root)

    scene_output = output_root / scene_id
    scene_output.mkdir(parents=True, exist_ok=True)
    stage_handle = scene["stage_instance"]["template_name"].split("/")[-1]
    stage_config_path = source_root / "stages" / f"{stage_handle}.stage_config.json"
    stage_config = read_json(stage_config_path)
    stage_mesh = load_mesh(source_root / "stages" / stage_config["render_asset"])
    stage_mesh.apply_transform(instance_transform(scene["stage_instance"]))
    assembled = [stage_mesh]
    objects = []
    keypoints = []
    rng = np.random.default_rng(seed)

    for index, instance in enumerate(scene.get("object_instances", [])):
        handle = instance["template_name"].split("/")[-1]
        if handle not in object_configs:
            raise FileNotFoundError(f"object config not found for template {handle}")
        config_path = object_configs[handle]
        config = read_json(config_path)
        mesh_local = load_mesh(config_path.parent / config["render_asset"])
        transform = instance_transform(instance)
        mesh_world = mesh_local.copy()
        mesh_world.apply_transform(transform)
        assembled.append(mesh_world)

        bounds = mesh_world.bounds
        extent = bounds[1] - bounds[0]
        object_id = f"object_{index:04d}"
        semantic_id = int(config.get("semantic_id", 0))
        category = semantic_names.get(semantic_id, "unknown")
        surface_area = float(mesh_world.area)
        reasons = []
        if float(np.max(extent)) < minimum_extent_m:
            reasons.append(f"longest_extent_below_{minimum_extent_m:g}m")
        if surface_area < minimum_surface_area_m2:
            reasons.append(f"surface_area_below_{minimum_surface_area_m2:g}m2")
        if category.lower() in EXCLUDED_CATEGORIES:
            reasons.append(f"excluded_category:{category.lower()}")
        try:
            anchor = mesh_world.bounding_box_oriented.centroid
            anchor_method = "obb_center"
        except (ValueError, RuntimeError):
            anchor = bounds.mean(axis=0)
            anchor_method = "aabb_center_fallback"

        record = {
            "object_id": object_id,
            "template_handle": handle,
            "semantic_id": semantic_id,
            "semantic_category": category,
            "translation_world": transform[:3, 3].tolist(),
            "transform_world_object": transform.tolist(),
            "aabb_min_world": bounds[0].tolist(),
            "aabb_max_world": bounds[1].tolist(),
            "extent_m": extent.tolist(),
            "surface_area_m2": surface_area,
            "anchor_world": np.asarray(anchor).tolist(),
            "anchor_method": anchor_method,
            "eligible_for_keypoints": not reasons,
            "keypoint_exclusion_reasons": reasons,
            "eligible_for_relations": bool(np.min(extent) >= 0.1),
        }
        objects.append(record)

        if not record["eligible_for_keypoints"] or not len(mesh_local.faces):
            continue
        points_local, face_ids = trimesh.sample.sample_surface(
            mesh_local, candidates_per_object, seed=rng
        )
        normals_local = mesh_local.face_normals[face_ids]
        linear = transform[:3, :3]
        normal_matrix = np.linalg.inv(linear).T
        points_world = (linear @ points_local.T).T + transform[:3, 3]
        normals_world = (normal_matrix @ normals_local.T).T
        normals_world /= np.maximum(np.linalg.norm(normals_world, axis=1, keepdims=True), 1e-12)
        for point_index, (local, world, normal, face_id) in enumerate(
            zip(points_local, points_world, normals_world, face_ids)
        ):
            keypoints.append(
                {
                    "point_id": f"{object_id}_p{point_index:03d}",
                    "point_type": "object_surface",
                    "object_id": object_id,
                    "semantic_id": semantic_id,
                    "semantic_category": category,
                    "position_object": local.tolist(),
                    "position_world": world.tolist(),
                    "normal_world": normal.tolist(),
                    "face_id": int(face_id),
                }
            )

    combined = trimesh.util.concatenate(assembled)
    assembled_path = scene_output / "assembled_scene.glb"
    combined.export(assembled_path)
    metadata = {
        "schema_version": "0.2.0",
        "scene_id": scene_id,
        "coordinate_system": {"up": "+Y", "camera_forward": "-Z", "unit": "meter"},
        "stage_handle": stage_handle,
        "object_instance_count": len(objects),
        "keypoint_eligible_object_count": sum(x["eligible_for_keypoints"] for x in objects),
        "candidate_keypoint_count": len(keypoints),
        "scene_aabb_min_world": combined.bounds[0].tolist(),
        "scene_aabb_max_world": combined.bounds[1].tolist(),
        "assembled_mesh": {
            "path": assembled_path.name,
            "vertices": int(len(combined.vertices)),
            "triangles": int(len(combined.faces)),
            "size_bytes": assembled_path.stat().st_size,
        },
    }
    write_json(scene_output / "scene_metadata.json", metadata)
    write_json(scene_output / "objects.json", {"schema_version": "0.2.0", "objects": objects})
    write_json(
        scene_output / "keypoints_candidates.json",
        {"schema_version": "0.2.0", "keypoints": keypoints},
    )
    reason_counts = Counter(reason for item in objects for reason in item["keypoint_exclusion_reasons"])
    write_json(
        scene_output / "object_filter_report.json",
        {
            "schema_version": "0.2.0",
            "scene_id": scene_id,
            "total_objects": len(objects),
            "eligible_objects": sum(x["eligible_for_keypoints"] for x in objects),
            "candidate_keypoints": len(keypoints),
            "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        },
    )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--candidates-per-object", type=int, default=40)
    parser.add_argument("--minimum-extent-m", type=float, default=0.20)
    parser.add_argument("--minimum-surface-area-m2", type=float, default=0.02)
    args = parser.parse_args()
    metadata = prepare_scene(
        args.source_root.resolve(),
        args.output_root.resolve(),
        args.scene_id,
        args.seed,
        args.candidates_per_object,
        args.minimum_extent_m,
        args.minimum_surface_area_m2,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
