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
from .scenarios import nominal_scenario, robustness_scenario

EVALUATION_FIELDS = (
    "policy",
    "variant",
    "source_run",
    "training_seed",
    "checkpoint_role",
    "evaluation_mode",
    "split",
    "track_id",
    "episode",
    "seed",
    "scenario_seed",
    "policy_seed",
    "initial_x",
    "initial_y",
    "longitudinal_offset",
    "lateral_offset",
    "position_offset",
    "initial_heading",
    "heading_offset",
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
    "simulated_completion_seconds",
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
    robustness: bool = False,
    random_policy_seed: int = 50_001,
    source_run: str = "",
    training_seed: int | str = "",
    checkpoint_role: str = "",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track_index, track in enumerate(tracks):
        for episode in range(episodes_per_track):
            seed = int(seeds[episode % len(seeds)])
            episode_policy_seed = random_policy_seed + track_index * 10_000 + episode
            episode_action = random_policy(episode_policy_seed) if policy == "random" else action
            env = DrivingEnv(track, max_steps=max_episode_steps)
            scenario = robustness_scenario(env, seed) if robustness else nominal_scenario(env, seed)
            observation, info = env.reset(seed=seed, initial_state=scenario.state)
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
                    "source_run": source_run,
                    "training_seed": training_seed,
                    "checkpoint_role": checkpoint_role,
                    "evaluation_mode": "robustness" if robustness else "nominal",
                    "split": split,
                    "track_id": info["track_id"],
                    "episode": episode,
                    "seed": seed,
                    "scenario_seed": scenario.seed,
                    "policy_seed": episode_policy_seed if policy == "random" else "",
                    "initial_x": scenario.initial_x,
                    "initial_y": scenario.initial_y,
                    "longitudinal_offset": scenario.longitudinal_offset,
                    "lateral_offset": scenario.lateral_offset,
                    "position_offset": scenario.position_offset,
                    "initial_heading": scenario.initial_heading,
                    "heading_offset": scenario.heading_offset,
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
                    "simulated_completion_seconds": env.step_count * env.dt if info["completed"] else "",
                }
            )
    return rows


def random_policy(seed: int, action_size: int = 5) -> Callable[[np.ndarray], int]:
    rng = np.random.default_rng(seed)
    return lambda observation: int(rng.integers(action_size))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nominal_rows = [row for row in rows if row.get("evaluation_mode", "nominal") == "nominal"]
    robustness_rows = [row for row in rows if row.get("evaluation_mode") == "robustness"]
    for row in rows:
        suffix = "_robustness" if row.get("evaluation_mode") == "robustness" else ""
        groups[f"{row['split']}{suffix}"].append(row)
    if nominal_rows:
        groups["overall"] = nominal_rows
    if robustness_rows:
        groups["robustness_overall"] = robustness_rows
    result: dict[str, dict[str, Any]] = {}
    for name, values in groups.items():
        successes = [float(row["successful_steps"]) for row in values if row["successful_steps"] != ""]
        simulated_times = [
            float(row["simulated_completion_seconds"])
            for row in values
            if row.get("simulated_completion_seconds", "") != ""
        ]
        result[name] = {
            "episodes": len(values),
            "completion_rate": fmean(bool(row["completed"]) for row in values),
            "mean_track_progress": fmean(float(row["max_progress"]) for row in values),
            "median_track_progress": median(float(row["max_progress"]) for row in values),
            "worst_case_track_progress": min(float(row["max_progress"]) for row in values),
            "collision_rate": fmean(bool(row["collision"]) for row in values),
            "stall_rate": fmean(bool(row["stalled"]) for row in values),
            "mean_episode_reward": fmean(float(row["episode_reward"]) for row in values),
            "mean_episode_length": fmean(int(row["episode_steps"]) for row in values),
            "mean_successful_completion_steps": fmean(successes) if successes else None,
            "median_successful_completion_steps": median(successes) if successes else None,
            "mean_simulated_completion_seconds": fmean(simulated_times) if simulated_times else None,
            "median_simulated_completion_seconds": median(simulated_times) if simulated_times else None,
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
    robustness: bool = False,
    source_run: str = "",
    training_seed: int | str = "",
    checkpoint_role: str = "best",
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
        robustness=robustness,
        source_run=source_run,
        training_seed=training_seed,
        checkpoint_role=checkpoint_role,
    )
