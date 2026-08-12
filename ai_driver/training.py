"""Headless, resumable DQN training and metric serialization."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from .dqn import DQNAgent, DQNConfig, ObservationVariant
from .environment import DrivingEnv
from .runtime import HELD_OUT_TRACKS, TRAIN_TRACKS, DeviceChoice, git_commit, print_device_report, select_device

TRAINING_FIELDS = (
    "episode",
    "environment_steps",
    "track_id",
    "episode_seed",
    "episode_reward",
    "episode_steps",
    "max_progress",
    "final_progress",
    "checkpoints_reached",
    "completed",
    "collision",
    "stalled",
    "termination_reason",
    "epsilon",
    "mean_loss",
    "training_updates",
    "elapsed_seconds",
)


@dataclass(frozen=True)
class TrainingProfile:
    episodes: int
    max_episode_steps: int
    dqn: dict[str, Any]


PROFILES = {
    "smoke": TrainingProfile(
        episodes=3,
        max_episode_steps=80,
        dqn={"replay_capacity": 1_000, "minimum_replay_size": 16, "batch_size": 8, "target_sync_interval": 10},
    ),
    "short": TrainingProfile(
        episodes=250,
        max_episode_steps=750,
        dqn={"replay_capacity": 30_000, "minimum_replay_size": 1_000, "batch_size": 64, "target_sync_interval": 500},
    ),
    "portfolio": TrainingProfile(
        episodes=2_000,
        max_episode_steps=1_500,
        dqn={"replay_capacity": 50_000, "minimum_replay_size": 2_000, "batch_size": 64, "target_sync_interval": 1_000},
    ),
}


@dataclass(frozen=True)
class TrainingConfig:
    variant: ObservationVariant
    tracks: tuple[Path, ...] = TRAIN_TRACKS
    episodes: int = 250
    max_episode_steps: int = 750
    seed: int = 7
    checkpoint_every: int = 25
    device: DeviceChoice = "auto"
    dqn: DQNConfig | None = None

    def agent_config(self) -> DQNConfig:
        return self.dqn or DQNConfig(variant=self.variant, seed=self.seed)


def profile_config(
    variant: ObservationVariant,
    profile: str,
    *,
    seed: int = 7,
    tracks: tuple[Path, ...] = TRAIN_TRACKS,
    device: DeviceChoice = "auto",
) -> TrainingConfig:
    selected = PROFILES[profile]
    dqn = DQNConfig(variant=variant, seed=seed, **selected.dqn)
    return TrainingConfig(
        variant=variant,
        tracks=tracks,
        episodes=selected.episodes,
        max_episode_steps=selected.max_episode_steps,
        seed=seed,
        device=device,
        dqn=dqn,
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _termination(info: dict[str, Any], truncated: bool, env: DrivingEnv) -> tuple[bool, str]:
    stalled = bool(truncated and env.stalled_count >= env.stall_steps)
    if info["completed"]:
        return stalled, "completed"
    if info["collision"]:
        return stalled, "collision"
    if stalled:
        return stalled, "stalled"
    return stalled, "step_limit"


def write_training_row(path: Path, row: dict[str, Any]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAINING_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in TRAINING_FIELDS})


def train(
    config: TrainingConfig,
    run_directory: Path,
    *,
    resume: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    if not config.tracks:
        raise ValueError("At least one training track is required")
    run_directory.mkdir(parents=True, exist_ok=True)
    checkpoint = run_directory / "checkpoint"
    metrics_path = run_directory / "training_metrics.csv"
    selected_device, device_report = select_device(config.device)
    if not quiet:
        print_device_report(device_report)

    if resume:
        if not (checkpoint / "agent_state.json").exists():
            raise FileNotFoundError(f"No resumable checkpoint found in {checkpoint}")
        agent = DQNAgent.load(checkpoint, device=selected_device)
        saved = DQNAgent.training_state(checkpoint)
        start_episode = int(saved.get("next_episode", 0))
        prior_elapsed = float(saved.get("elapsed_seconds", 0.0))
        if agent.variant != config.variant:
            raise ValueError(f"Checkpoint variant is {agent.variant}, not {config.variant}")
    else:
        agent = DQNAgent(config.agent_config(), device=selected_device)
        start_episode = 0
        prior_elapsed = 0.0

    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    environment_example = DrivingEnv(config.tracks[0])
    metadata = {
        "run_id": run_directory.name,
        "timestamp_utc": timestamp,
        "git_commit": git_commit(),
        "status": "running",
        "variant": config.variant,
        "training_tracks": [str(path) for path in config.tracks],
        "held_out_tracks": [str(path) for path in HELD_OUT_TRACKS],
        "seed": config.seed,
        "episode_budget": config.episodes,
        "max_episode_steps": config.max_episode_steps,
        "checkpoint_every": config.checkpoint_every,
        "dqn": asdict(agent.config),
        "network_architecture": [agent.config.observation_size, *agent.config.hidden_layers, agent.config.action_size],
        "optimizer": type(agent.optimizer).__name__,
        "environment": {
            "time_step_seconds": environment_example.dt,
            "stall_steps": environment_example.stall_steps,
            "reward": asdict(environment_example.rewards),
            "vehicle": asdict(environment_example.vehicle.config),
        },
        "runtime": device_report,
    }
    _write_json(run_directory / "metadata.json", metadata)

    completed_episode = start_episode
    interrupted = False
    try:
        for episode in range(start_episode, config.episodes):
            track = config.tracks[episode % len(config.tracks)]
            episode_seed = config.seed + episode
            env = DrivingEnv(track, max_steps=config.max_episode_steps)
            observation, info = env.reset(seed=episode_seed)
            reward_total = 0.0
            max_progress = float(info["progress"])
            checkpoints_reached = 0
            losses: list[float] = []
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.act(observation, explore=True)
                next_observation, reward, terminated, truncated, info = env.step(action)
                agent.remember(observation, action, reward, next_observation, terminated or truncated)
                loss = agent.train_step()
                if loss is not None:
                    losses.append(loss)
                observation = next_observation
                reward_total += reward
                max_progress = max(max_progress, float(info["progress"]))
                checkpoints_reached = max(checkpoints_reached, int(info["checkpoint_index"]))
            stalled, reason = _termination(info, truncated, env)
            elapsed = prior_elapsed + time.perf_counter() - started
            row = {
                "episode": episode,
                "environment_steps": agent.environment_steps,
                "track_id": info["track_id"],
                "episode_seed": episode_seed,
                "episode_reward": reward_total,
                "episode_steps": env.step_count,
                "max_progress": max_progress,
                "final_progress": float(info["progress"]),
                "checkpoints_reached": checkpoints_reached,
                "completed": bool(info["completed"]),
                "collision": bool(info["collision"]),
                "stalled": stalled,
                "termination_reason": reason,
                "epsilon": agent.epsilon,
                "mean_loss": fmean(losses) if losses else "",
                "training_updates": agent.training_updates,
                "elapsed_seconds": elapsed,
            }
            write_training_row(metrics_path, row)
            completed_episode = episode + 1
            if not quiet:
                print(
                    f"episode {episode + 1}/{config.episodes} track={info['track_id']} "
                    f"reward={reward_total:.2f} progress={max_progress:.1%} "
                    f"epsilon={agent.epsilon:.3f} reason={reason}"
                )
            if completed_episode % config.checkpoint_every == 0:
                agent.save(
                    checkpoint,
                    training_state={"next_episode": completed_episode, "elapsed_seconds": elapsed},
                )
    except KeyboardInterrupt:
        interrupted = True
        if not quiet:
            print("Training interrupted; saving the last completed episode.")
    finally:
        elapsed = prior_elapsed + time.perf_counter() - started
        agent.save(
            checkpoint,
            training_state={"next_episode": completed_episode, "elapsed_seconds": elapsed},
        )
        metadata.update(
            {
                "status": "interrupted" if interrupted else "complete",
                "completed_episodes": completed_episode,
                "environment_steps": agent.environment_steps,
                "training_updates": agent.training_updates,
                "final_epsilon": agent.epsilon,
                "wall_clock_seconds": elapsed,
            }
        )
        _write_json(run_directory / "metadata.json", metadata)
        _write_json(run_directory / "summary.json", metadata)
    if not quiet:
        print(f"Checkpoint: {checkpoint}")
        print(f"Metrics: {metrics_path}")
    return metadata


def with_overrides(config: TrainingConfig, **values: Any) -> TrainingConfig:
    dqn_values = values.pop("dqn", None)
    result = replace(config, **values)
    return replace(result, dqn=dqn_values) if dqn_values is not None else result
