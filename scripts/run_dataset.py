#!/usr/bin/env python3
"""Run raw-HSSD preparation, Habitat generation, and fixed-16 export."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARE = PROJECT_ROOT / "pipeline" / "prepare_scene.py"
HABITAT = PROJECT_ROOT / "pipeline" / "generate_habitat.py"
EXPORT = PROJECT_ROOT / "scripts" / "export_scene.py"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_scene_ids(source_root: Path) -> list[str]:
    return sorted(path.name.removesuffix(".scene_instance.json") for path in (source_root / "scenes").glob("*.scene_instance.json"))


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            check=False,
        )
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def process_scene(
    scene_id: str,
    gpu_id: int,
    base_config: dict,
    source_root: Path,
    output_root: Path,
    export_root: Path,
    resume: bool,
) -> dict:
    scene_root = output_root / scene_id
    version = str(base_config.get("output_version", "dataset_v4"))
    dataset_v4 = scene_root / version
    sample_path = export_root / f"{scene_id}_sequence_00_16f.npz"
    status_path = scene_root / "pipeline_status.json"
    logs = scene_root / "logs"
    status = {"scene_id": scene_id, "gpu_device_id": gpu_id, "status": "running"}
    write_json(status_path, status)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    try:
        prerequisites = [scene_root / "objects.json", scene_root / "keypoints_candidates.json"]
        if not (resume and all(path.is_file() for path in prerequisites)):
            run_command(
                [
                    sys.executable,
                    str(PREPARE),
                    "--source-root",
                    str(source_root),
                    "--output-root",
                    str(output_root),
                    "--scene-id",
                    scene_id,
                    "--seed",
                    str(base_config.get("seed", 20260721)),
                    "--candidates-per-object",
                    str(base_config.get("preparation", {}).get("candidates_per_object", 40)),
                    "--minimum-extent-m",
                    str(base_config.get("preparation", {}).get("minimum_extent_m", 0.20)),
                    "--minimum-surface-area-m2",
                    str(base_config.get("preparation", {}).get("minimum_surface_area_m2", 0.02)),
                ],
                logs / "01_prepare.log",
                env,
            )

        scene_config = dict(base_config)
        scene_config.update(
            {
                "hssd_root_wsl": str(source_root),
                "output_root_wsl": str(output_root),
                "scene_id": scene_id,
                "gpu_device_id": gpu_id,
            }
        )
        config_path = scene_root / "resolved_config.json"
        write_json(config_path, scene_config)
        validation = dataset_v4 / "audit" / "validation_report.json"
        if not (resume and validation.is_file() and read_json(validation).get("status") == "passed_v3"):
            run_command(
                [sys.executable, str(HABITAT), "--config", str(config_path)],
                logs / "02_habitat.log",
                env,
            )

        if not (resume and sample_path.is_file()):
            run_command(
                [
                    sys.executable,
                    str(EXPORT),
                    "--dataset-v4",
                    str(dataset_v4),
                    "--output",
                    str(export_root),
                ],
                logs / "03_export.log",
                env,
            )
        if not sample_path.is_file():
            raise FileNotFoundError(f"expected fixed-16 sample was not created: {sample_path}")
        status.update({"status": "passed", "sample": str(sample_path)})
    except Exception as exc:
        status.update(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    write_json(status_path, status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene-ids", nargs="+", default=["all"])
    parser.add_argument("--gpu-devices", type=int, nargs="+", default=[0])
    parser.add_argument("--export-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    export_root = (args.export_root or output_root / "npz_16f").resolve()
    export_root.mkdir(parents=True, exist_ok=True)
    available = discover_scene_ids(source_root)
    requested = available if args.scene_ids == ["all"] else args.scene_ids
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"scene IDs not found in raw HSSD: {missing}")
    if not requested:
        raise ValueError("no scene instances found")
    if len(set(args.gpu_devices)) != len(args.gpu_devices):
        raise ValueError("GPU device IDs must be unique")

    base_config = read_json(args.config)
    tasks: queue.Queue[str] = queue.Queue()
    for scene_id in requested:
        tasks.put(scene_id)
    results = []
    lock = threading.Lock()

    def worker(gpu_id: int) -> None:
        while True:
            try:
                scene_id = tasks.get_nowait()
            except queue.Empty:
                return
            result = process_scene(
                scene_id,
                gpu_id,
                base_config,
                source_root,
                output_root,
                export_root,
                args.resume,
            )
            with lock:
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            tasks.task_done()

    workers = [threading.Thread(target=worker, args=(gpu,), daemon=False) for gpu in args.gpu_devices]
    for worker_thread in workers:
        worker_thread.start()
    for worker_thread in workers:
        worker_thread.join()

    results.sort(key=lambda item: item["scene_id"])
    summary = {
        "scene_count": len(results),
        "passed": sum(item["status"] == "passed" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "results": results,
    }
    write_json(output_root / "dataset_run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
