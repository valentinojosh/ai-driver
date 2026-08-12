"""Deterministic training-track validation for best-policy selection."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .dqn import DQNAgent
from .evaluation import aggregate, evaluate_policy
from .runtime import TRAIN_TRACKS

VALIDATION_FIELDS = (
    "training_episode",
    "environment_steps",
    "completion_rate",
    "mean_track_progress",
    "median_track_progress",
    "collision_rate",
    "stall_rate",
    "mean_episode_reward",
    "mean_episode_length",
    "mean_successful_completion_steps",
    "selected_best",
)


def ensure_training_only(tracks: tuple[Path, ...] | list[Path]) -> None:
    training = {path.resolve() for path in TRAIN_TRACKS}
    leaked = [path for path in tracks if path.resolve() not in training]
    if leaked:
        raise ValueError(f"Only curated training tracks may be used for training or model selection: {leaked}")


def run_validation(
    agent: DQNAgent,
    tracks: tuple[Path, ...] | list[Path],
    *,
    seed: int,
    max_episode_steps: int,
) -> dict[str, Any]:
    """Evaluate greedily on one fixed nominal-start episode per training track."""
    ensure_training_only(tracks)
    rows: list[dict[str, Any]] = []
    for index, track in enumerate(tracks):
        rows.extend(
            evaluate_policy(
                lambda observation: agent.act(observation, explore=False),
                [track],
                seeds=[seed + index],
                episodes_per_track=1,
                policy="validation",
                variant=agent.variant,
                split="training_validation",
                max_episode_steps=max_episode_steps,
            )
        )
    return aggregate(rows)["overall"]


def validation_rank(metrics: dict[str, Any], *, max_episode_steps: int) -> tuple[float, ...]:
    """Lexicographically rank completion, progress, reward, then completion speed."""
    successful_steps = metrics.get("mean_successful_completion_steps")
    speed_rank = -float(successful_steps if successful_steps is not None else max_episode_steps + 1)
    return (
        float(metrics["completion_rate"]),
        float(metrics["mean_track_progress"]),
        float(metrics["mean_episode_reward"]),
        speed_rank,
    )


def write_validation_row(path: Path, row: dict[str, Any]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=VALIDATION_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in VALIDATION_FIELDS})
