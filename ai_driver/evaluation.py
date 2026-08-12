"""Deterministic DQN and seeded random-policy evaluation."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any, Callable

import numpy as np

from .dqn import DQNAgent
from .environment import DrivingEnv

EVALUATION_FIELDS = (
    "policy",
    "variant",
    "split",
    "track_id",
    "episode",
    "seed",
    "episode_reward",
    "episode_steps",
    "max_progress",
    "final_progress",
    "checkpoints_reached",
    "completed",
    "collision",
    "stalled",
    "termination_reason",
    "successful_steps",
)


def _termination(info: dict[str, Any], truncated: bool, env: DrivingEnv) -> tuple[bool, str]:
    stalled = bool(truncated and env.stalled_count >= env.stall_steps)
    if info["completed"]:
        return stalled, "completed"
    if info["collision"]:
        return stalled, "collision"
    if stalled:
        return stalled, "stalled"
    return stalled, "step_limit"


def evaluate_policy(
    action: Callable[[np.ndarray], int],
    tracks: list[Path] | tuple[Path, ...],
    *,
    seeds: list[int] | tuple[int, ...],
    episodes_per_track: int,
    policy: str,
    variant: str,
    split: str,
    max_episode_steps: int = 1_500,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track in tracks:
        for episode in range(episodes_per_track):
            seed = int(seeds[episode % len(seeds)])
            episode_action = random_policy(seed) if policy == "random" else action
            env = DrivingEnv(track, max_steps=max_episode_steps)
            observation, info = env.reset(seed=seed)
            reward_total = 0.0
            max_progress = float(info["progress"])
            checkpoints_reached = 0
            terminated = truncated = False
            while not (terminated or truncated):
                observation, reward, terminated, truncated, info = env.step(episode_action(observation))
                reward_total += reward
                max_progress = max(max_progress, float(info["progress"]))
                checkpoints_reached = max(checkpoints_reached, int(info["checkpoint_index"]))
            stalled, reason = _termination(info, truncated, env)
            rows.append(
                {
                    "policy": policy,
                    "variant": variant,
                    "split": split,
                    "track_id": info["track_id"],
                    "episode": episode,
                    "seed": seed,
                    "episode_reward": reward_total,
                    "episode_steps": env.step_count,
                    "max_progress": max_progress,
                    "final_progress": float(info["progress"]),
                    "checkpoints_reached": checkpoints_reached,
                    "completed": bool(info["completed"]),
                    "collision": bool(info["collision"]),
                    "stalled": stalled,
                    "termination_reason": reason,
                    "successful_steps": env.step_count if info["completed"] else "",
                }
            )
    return rows


def random_policy(seed: int, action_size: int = 5) -> Callable[[np.ndarray], int]:
    rng = np.random.default_rng(seed)
    return lambda observation: int(rng.integers(action_size))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["split"])].append(row)
    groups["overall"] = rows
    result: dict[str, dict[str, Any]] = {}
    for name, values in groups.items():
        successes = [float(row["successful_steps"]) for row in values if row["successful_steps"] != ""]
        result[name] = {
            "episodes": len(values),
            "completion_rate": fmean(bool(row["completed"]) for row in values),
            "mean_track_progress": fmean(float(row["max_progress"]) for row in values),
            "median_track_progress": median(float(row["max_progress"]) for row in values),
            "collision_rate": fmean(bool(row["collision"]) for row in values),
            "stall_rate": fmean(bool(row["stalled"]) for row in values),
            "mean_episode_reward": fmean(float(row["episode_reward"]) for row in values),
            "mean_episode_length": fmean(int(row["episode_steps"]) for row in values),
            "mean_successful_completion_steps": fmean(successes) if successes else None,
        }
    return result


def write_evaluation(output: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    metrics = output / "evaluation_metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"policies": {}}
    for key in sorted({(str(row["policy"]), str(row["variant"])) for row in rows}):
        selected = [row for row in rows if (str(row["policy"]), str(row["variant"])) == key]
        summary["policies"][f"{key[0]}:{key[1]}"] = aggregate(selected)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_agent(
    checkpoint: Path,
    tracks: list[Path] | tuple[Path, ...],
    *,
    seeds: list[int] | tuple[int, ...],
    episodes_per_track: int,
    split: str,
    device: str = "/CPU:0",
    max_episode_steps: int = 1_500,
) -> list[dict[str, Any]]:
    agent = DQNAgent.load(checkpoint, device=device, epsilon=0.0, resume_training=False)
    return evaluate_policy(
        lambda observation: agent.act(observation, explore=False),
        tracks,
        seeds=seeds,
        episodes_per_track=episodes_per_track,
        policy="dqn",
        variant=agent.variant,
        split=split,
        max_episode_steps=max_episode_steps,
    )
