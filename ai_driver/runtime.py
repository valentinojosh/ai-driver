"""Runtime paths, device selection, and reproducibility metadata."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any, Literal

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
TRAIN_TRACKS = tuple(sorted((ROOT / "tracks" / "train").glob("*.json")))
DEVELOPMENT_TRACKS = tuple(sorted((ROOT / "tracks" / "eval").glob("*.json")))
FINAL_BLIND_TRACKS = tuple(sorted((ROOT / "tracks" / "final").glob("*.json")))
# Backward-compatible name for callers that still use the earlier two-way taxonomy.
HELD_OUT_TRACKS = DEVELOPMENT_TRACKS
CURATED_TRACKS = (*TRAIN_TRACKS, *DEVELOPMENT_TRACKS, *FINAL_BLIND_TRACKS)
DeviceChoice = Literal["auto", "cpu", "gpu"]


def track_split(path: Path) -> str | None:
    """Classify a curated track without treating custom tracks as experiment data."""
    resolved = path.resolve()
    for split, tracks in (
        ("training", TRAIN_TRACKS),
        ("development", DEVELOPMENT_TRACKS),
        ("final_blind", FINAL_BLIND_TRACKS),
    ):
        if resolved in {track.resolve() for track in tracks}:
            return split
    return None


def evaluation_tracks(split: str) -> tuple[Path, ...]:
    """Return the curated tracks for an explicit evaluation split."""
    canonical = "development" if split == "held_out" else split
    choices = {
        "training": TRAIN_TRACKS,
        "development": DEVELOPMENT_TRACKS,
        "final_blind": FINAL_BLIND_TRACKS,
    }
    try:
        return choices[canonical]
    except KeyError as error:
        raise ValueError(f"Unknown evaluation split: {split}") from error


def ensure_evaluation_split(tracks: list[Path] | tuple[Path, ...], split: str) -> None:
    """Prevent curated tracks from being evaluated under a misleading split label."""
    canonical = "development" if split == "held_out" else split
    classifications = [(path, track_split(path)) for path in tracks]
    if canonical == "final_blind":
        mismatches = [path for path, actual in classifications if actual != "final_blind"]
    else:
        mismatches = [path for path, actual in classifications if actual not in (None, canonical)]
    if mismatches:
        raise ValueError(f"Tracks do not belong to the {canonical!r} split: {mismatches}")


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
