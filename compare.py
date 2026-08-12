"""Run or resume the complete random/sensor-only/track-aware experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ai_driver.evaluation import EVALUATION_FIELDS, evaluate_agent, evaluate_policy, random_policy
from ai_driver.reporting import generate_report
from ai_driver.runtime import HELD_OUT_TRACKS, ROOT, TRAIN_TRACKS, print_device_report, select_device
from ai_driver.training import PROFILES, best_checkpoint_path, latest_checkpoint_path, profile_config, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="short")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--robustness-seeds", type=int, nargs="+", default=[401, 402, 403])
    parser.add_argument("--episodes-per-track", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "comparative-experiment")
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args()


def _is_complete(run_directory: Path, episodes: int) -> bool:
    summary = run_directory / "summary.json"
    if not summary.exists():
        return False
    value = json.loads(summary.read_text(encoding="utf-8"))
    return value.get("status") == "complete" and int(value.get("completed_episodes", 0)) >= episodes


def main() -> None:
    args = parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        generate_report(output)
        print(f"Report: {output / 'comparison.md'}")
        return
    device, report = select_device(args.device)
    print_device_report(report)
    experiment_config = {
        "profile": args.profile,
        "training_seeds": args.seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "robustness_seeds": args.robustness_seeds,
        "episodes_per_track": args.episodes_per_track,
        "training_tracks": [str(path) for path in TRAIN_TRACKS],
        "held_out_tracks": [str(path) for path in HELD_OUT_TRACKS],
        "controlled_variable": "observation representation",
    }
    (output / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for seed in args.seeds:
        for variant in ("sensor_only", "track_aware"):
            config = profile_config(variant, args.profile, seed=seed, device=args.device)
            run_directory = output / "runs" / f"{variant}-seed-{seed}"
            if not _is_complete(run_directory, config.episodes):
                resume = (latest_checkpoint_path(run_directory) / "agent_state.json").exists()
                train(config, run_directory, resume=resume)
            for split, tracks in (("training", TRAIN_TRACKS), ("held_out", HELD_OUT_TRACKS)):
                for robustness, seeds in ((False, args.evaluation_seeds), (True, args.robustness_seeds)):
                    rows.extend(
                        evaluate_agent(
                            best_checkpoint_path(run_directory),
                            tracks,
                            seeds=seeds,
                            episodes_per_track=args.episodes_per_track,
                            split=split,
                            device=device,
                            max_episode_steps=config.max_episode_steps,
                            robustness=robustness,
                        )
                    )
    for split, tracks in (("training", TRAIN_TRACKS), ("held_out", HELD_OUT_TRACKS)):
        for robustness, seeds in ((False, args.evaluation_seeds), (True, args.robustness_seeds)):
            rows.extend(
                evaluate_policy(
                    random_policy(50_001),
                    tracks,
                    seeds=seeds,
                    episodes_per_track=args.episodes_per_track,
                    policy="random",
                    variant="none",
                    split=split,
                    max_episode_steps=PROFILES[args.profile].max_episode_steps,
                    robustness=robustness,
                    random_policy_seed=50_001,
                )
            )
    metrics = output / "evaluation_metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    generate_report(output)
    print(f"Comparison report: {output / 'comparison.md'}")
    print(f"Machine-readable summary: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
