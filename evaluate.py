"""Evaluate a deterministic DQN checkpoint or seeded random policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_driver.evaluation import evaluate_agent, evaluate_policy, random_policy, write_evaluation
from ai_driver.runtime import ROOT, ensure_evaluation_split, evaluation_tracks, print_device_report, resolve_paths, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--random", action="store_true", help="Evaluate a non-learning random policy")
    parser.add_argument("--tracks", type=Path, nargs="+")
    parser.add_argument(
        "--split",
        choices=("training", "development", "held_out", "final_blind"),
        default="development",
        help="Use final_blind only for the deliberately unblinded final evaluation",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--episodes-per-track", type=int, default=3)
    parser.add_argument("--max-episode-steps", type=int, default=1_500)
    parser.add_argument("--robustness", action="store_true", help="Use seeded, safe start perturbations")
    parser.add_argument("--random-policy-seed", type=int, default=50001)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.random and args.checkpoint is None:
        raise SystemExit("Provide --checkpoint or --random")
    tracks = resolve_paths(args.tracks or list(evaluation_tracks(args.split)))
    try:
        ensure_evaluation_split(tracks, args.split)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if args.random:
        rows = evaluate_policy(
            random_policy(args.seeds[0]),
            tracks,
            seeds=args.seeds,
            episodes_per_track=args.episodes_per_track,
            policy="random",
            variant="none",
            split=args.split,
            max_episode_steps=args.max_episode_steps,
            robustness=args.robustness,
            random_policy_seed=args.random_policy_seed,
        )
    else:
        device, report = select_device(args.device)
        print_device_report(report)
        checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
        rows = evaluate_agent(
            checkpoint,
            tracks,
            seeds=args.seeds,
            episodes_per_track=args.episodes_per_track,
            split=args.split,
            device=device,
            max_episode_steps=args.max_episode_steps,
            robustness=args.robustness,
        )
    summary = write_evaluation(output, rows)
    print(f"Evaluation metrics: {output / 'evaluation_metrics.csv'}")
    print(f"Summary: {output / 'summary.json'}")
    for policy, values in summary["policies"].items():
        category = f"{args.split}_robustness" if args.robustness else args.split
        split = values.get(category, values.get("robustness_overall", values.get("overall")))
        print(
            f"{policy}: completion={split['completion_rate']:.1%} "
            f"progress={split['mean_track_progress']:.1%} collision={split['collision_rate']:.1%}"
        )


if __name__ == "__main__":
    main()
