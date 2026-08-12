"""Train or resume a headless AI Driver DQN run."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from ai_driver.dqn import DQNConfig
from ai_driver.runtime import ROOT, TRAIN_TRACKS, resolve_paths
from ai_driver.training import PROFILES, TrainingConfig, profile_config, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("sensor_only", "track_aware"), default="track_aware")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="short")
    parser.add_argument("--tracks", type=Path, nargs="+", default=list(TRAIN_TRACKS))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--validation-every", type=int, default=25)
    parser.add_argument("--validation-seed", type=int, default=10001)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--resume", type=Path, help="Run directory containing checkpoint/")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--replay-capacity", type=int)
    parser.add_argument("--minimum-replay-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--target-sync-interval", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracks = tuple(resolve_paths(args.tracks))
    config = profile_config(args.variant, args.profile, seed=args.seed, tracks=tracks, device=args.device)
    dqn_values = config.agent_config().__dict__.copy()
    for argument, key in (
        (args.learning_rate, "learning_rate"),
        (args.gamma, "gamma"),
        (args.replay_capacity, "replay_capacity"),
        (args.minimum_replay_size, "minimum_replay_size"),
        (args.batch_size, "batch_size"),
        (args.target_sync_interval, "target_sync_interval"),
    ):
        if argument is not None:
            dqn_values[key] = argument
    config = replace(
        config,
        episodes=args.episodes or config.episodes,
        max_episode_steps=args.max_episode_steps or config.max_episode_steps,
        checkpoint_every=args.checkpoint_every,
        validation_every=args.validation_every,
        validation_seed=args.validation_seed,
        early_stopping_patience=args.early_stopping_patience,
        dqn=DQNConfig(**dqn_values),
    )
    if args.resume:
        run_directory = args.resume if args.resume.is_absolute() else ROOT / args.resume
        metadata = run_directory / "metadata.json"
        if metadata.exists():
            import json

            saved = json.loads(metadata.read_text(encoding="utf-8"))
            config = replace(
                config,
                variant=saved["variant"],
                tracks=tuple(Path(path) for path in saved["training_tracks"]),
                seed=int(saved["seed"]),
                dqn=DQNConfig.from_dict(saved["dqn"]),
            )
        train(config, run_directory, resume=True)
    else:
        default_name = f"{args.variant}-seed-{args.seed}"
        run_directory = args.run_dir or ROOT / "results" / "runs" / default_name
        train(config, run_directory if run_directory.is_absolute() else ROOT / run_directory)


if __name__ == "__main__":
    main()
