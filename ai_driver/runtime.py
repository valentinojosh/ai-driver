"""Runtime paths, device selection, and reproducibility metadata."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any, Literal

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
TRAIN_TRACKS = tuple(sorted((ROOT / "tracks" / "train").glob("*.json")))
HELD_OUT_TRACKS = tuple(sorted((ROOT / "tracks" / "eval").glob("*.json")))
DeviceChoice = Literal["auto", "cpu", "gpu"]


def resolve_paths(values: list[Path] | tuple[Path, ...]) -> list[Path]:
    return [value if value.is_absolute() else ROOT / value for value in values]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def select_device(choice: DeviceChoice = "auto") -> tuple[str, dict[str, Any]]:
    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    if choice == "gpu" and not gpus:
        raise RuntimeError("GPU requested, but TensorFlow reports no visible GPU device")
    selected = "/GPU:0" if gpus and choice != "cpu" else "/CPU:0"
    report = {
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "visible_cpu_devices": [device.name for device in cpus],
        "visible_gpu_devices": [device.name for device in gpus],
        "requested_device": choice,
        "selected_device": selected,
        "gpu_acceleration_active": selected.startswith("/GPU"),
    }
    return selected, report


def print_device_report(report: dict[str, Any]) -> None:
    print(f"TensorFlow {report['tensorflow_version']}")
    print(f"CPU devices: {report['visible_cpu_devices'] or 'none'}")
    print(f"GPU devices: {report['visible_gpu_devices'] or 'none'}")
    print(f"Selected device: {report['selected_device']}")
    print(f"GPU acceleration active: {report['gpu_acceleration_active']}")
