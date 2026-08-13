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
from .runtime import DEVELOPMENT_TRACKS, FINAL_BLIND_TRACKS, TRAIN_TRACKS, DeviceChoice, git_commit, print_device_report, select_device
from .validation import ensure_training_only, run_validation, validation_rank, write_validation_row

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
    validation_every: int = 25
    validation_seed: int = 10_001
    early_stopping_patience: int | None = None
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
    ensure_training_only(config.tracks)
    if config.validation_every <= 0 or config.checkpoint_every <= 0:
        raise ValueError("Checkpoint and validation intervals must be positive")
    run_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_root = run_directory / "checkpoint"
    latest_checkpoint = checkpoint_root / "latest"
    best_checkpoint = checkpoint_root / "best"
    metrics_path = run_directory / "training_metrics.csv"
    validation_path = run_directory / "validation_metrics.csv"
    selected_device, device_report = select_device(config.device)
    if not quiet:
        print_device_report(device_report)

    if resume:
        resume_checkpoint = (
            latest_checkpoint
            if (latest_checkpoint / "agent_state.json").exists()
            else checkpoint_root
        )
        if not (resume_checkpoint / "agent_state.json").exists():
            raise FileNotFoundError(f"No resumable checkpoint found in {latest_checkpoint}")
        agent = DQNAgent.load(resume_checkpoint, device=selected_device)
        saved = DQNAgent.training_state(resume_checkpoint)
        start_episode = int(saved.get("next_episode", 0))
        prior_elapsed = float(saved.get("elapsed_seconds", 0.0))
        best_rank = tuple(float(value) for value in saved.get("best_validation_rank", [])) or None
        best_metrics = saved.get("best_validation_metrics")
        best_episode = saved.get("best_validation_episode")
        best_environment_step = saved.get("best_validation_environment_step")
        validations_without_improvement = int(saved.get("validations_without_improvement", 0))
        if agent.variant != config.variant:
            raise ValueError(f"Checkpoint variant is {agent.variant}, not {config.variant}")
    else:
        agent = DQNAgent(config.agent_config(), device=selected_device)
        start_episode = 0
        prior_elapsed = 0.0
        best_rank = None
        best_metrics = None
        best_episode = None
        best_environment_step = None
        validations_without_improvement = 0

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
        "development_tracks": [str(path) for path in DEVELOPMENT_TRACKS],
        "held_out_tracks": [str(path) for path in DEVELOPMENT_TRACKS],
        "final_blind_tracks": [str(path) for path in FINAL_BLIND_TRACKS],
        "seed": config.seed,
        "episode_budget": config.episodes,
        "max_episode_steps": config.max_episode_steps,
        "checkpoint_every": config.checkpoint_every,
        "validation_every": config.validation_every,
        "validation_seed": config.validation_seed,
        "early_stopping_patience": config.early_stopping_patience,
        "model_selection_tracks": [str(path) for path in config.tracks],
        "model_selection_uses_development_tracks": False,
        "model_selection_uses_held_out_tracks": False,
        "model_selection_uses_final_blind_tracks": False,
        "best_checkpoint_ranking": [
            "completion_rate",
            "mean_track_progress",
            "mean_episode_reward",
            "lower_mean_successful_completion_steps",
        ],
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
    early_stopped = False
    latest_validation_metrics: dict[str, Any] | None = None

    def training_state(elapsed: float) -> dict[str, Any]:
        return {
            "next_episode": completed_episode,
            "elapsed_seconds": elapsed,
            "best_validation_rank": list(best_rank) if best_rank is not None else [],
            "best_validation_metrics": best_metrics,
            "best_validation_episode": best_episode,
            "best_validation_environment_step": best_environment_step,
            "validations_without_improvement": validations_without_improvement,
        }

    def validate_and_select(elapsed: float) -> None:
        nonlocal best_rank, best_metrics, best_episode, best_environment_step
        nonlocal validations_without_improvement, latest_validation_metrics
        metrics = run_validation(
            agent,
            config.tracks,
            seed=config.validation_seed,
            max_episode_steps=config.max_episode_steps,
        )
        rank = validation_rank(metrics, max_episode_steps=config.max_episode_steps)
        improved = best_rank is None or rank > best_rank
        latest_validation_metrics = metrics
        if improved:
            best_rank = rank
            best_metrics = metrics
            best_episode = completed_episode
            best_environment_step = agent.environment_steps
            validations_without_improvement = 0
            agent.save_policy(
                best_checkpoint,
                policy_state={
                    "selected_at_episode": completed_episode,
                    "selected_at_environment_step": agent.environment_steps,
                    "validation_seed": config.validation_seed,
                    "validation_tracks": [str(path) for path in config.tracks],
                    "validation_metrics": metrics,
                    "validation_rank": list(rank),
                    "development_used_for_selection": False,
                    "held_out_used_for_selection": False,
                    "final_blind_used_for_selection": False,
                },
            )
        else:
            validations_without_improvement += 1
        write_validation_row(
            validation_path,
            {
                "training_episode": completed_episode,
                "environment_steps": agent.environment_steps,
                **metrics,
                "selected_best": improved,
            },
        )
        agent.save(latest_checkpoint, training_state=training_state(elapsed))
        if not quiet:
            print(
                f"validation episode={completed_episode} completion={metrics['completion_rate']:.1%} "
                f"progress={metrics['mean_track_progress']:.1%} best={improved}"
            )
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
                    latest_checkpoint,
                    training_state=training_state(elapsed),
                )
            if completed_episode % config.validation_every == 0 or completed_episode == config.episodes:
                validate_and_select(elapsed)
                if (
                    config.early_stopping_patience is not None
                    and validations_without_improvement >= config.early_stopping_patience
                ):
                    early_stopped = True
                    if not quiet:
                        print("Early stopping patience reached after deterministic validation.")
                    break
    except KeyboardInterrupt:
        interrupted = True
        if not quiet:
            print("Training interrupted; saving the last completed episode.")
    finally:
        elapsed = prior_elapsed + time.perf_counter() - started
        if completed_episode > 0 and best_rank is None:
            validate_and_select(elapsed)
        agent.save(
            latest_checkpoint,
            training_state=training_state(elapsed),
        )
        final_rank = (
            validation_rank(latest_validation_metrics, max_episode_steps=config.max_episode_steps)
            if latest_validation_metrics is not None
            else None
        )
        metadata.update(
            {
                "status": "interrupted" if interrupted else "complete",
                "completed_episodes": completed_episode,
                "environment_steps": agent.environment_steps,
                "training_updates": agent.training_updates,
                "final_epsilon": agent.epsilon,
                "wall_clock_seconds": elapsed,
                "early_stopped": early_stopped,
                "latest_checkpoint": str(latest_checkpoint),
                "best_checkpoint": str(best_checkpoint) if best_checkpoint.exists() else None,
                "best_validation_episode": best_episode,
                "best_validation_environment_step": best_environment_step,
                "best_validation_metrics": best_metrics,
                "latest_validation_metrics": latest_validation_metrics,
                "final_policy_worse_than_best": bool(
                    final_rank is not None and best_rank is not None and final_rank < best_rank
                ),
            }
        )
        _write_json(run_directory / "metadata.json", metadata)
        _write_json(run_directory / "summary.json", metadata)
    if not quiet:
        print(f"Latest resumable checkpoint: {latest_checkpoint}")
        print(f"Best inference checkpoint: {best_checkpoint}")
        print(f"Metrics: {metrics_path}")
        print(f"Validation metrics: {validation_path}")
    return metadata


def with_overrides(config: TrainingConfig, **values: Any) -> TrainingConfig:
    dqn_values = values.pop("dqn", None)
    result = replace(config, **values)
    return replace(result, dqn=dqn_values) if dqn_values is not None else result


def latest_checkpoint_path(run_directory: Path) -> Path:
    modern = run_directory / "checkpoint" / "latest"
    return modern if (modern / "agent_state.json").exists() else run_directory / "checkpoint"


def best_checkpoint_path(run_directory: Path) -> Path:
    best = run_directory / "checkpoint" / "best"
    return best if (best / "agent_state.json").exists() else latest_checkpoint_path(run_directory)
