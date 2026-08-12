"""Aggregate experiment metrics into portable JSON, Markdown, and charts."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from .evaluation import aggregate


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _training_efficiency(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {
            "episodes_to_first_completion": None,
            "environment_steps_to_first_completion": None,
            "episodes_to_75_percent_progress": None,
            "environment_steps_to_75_percent_progress": None,
            "wall_clock_seconds_to_75_percent_progress": None,
            "final_20_episode_mean_reward": None,
            "final_20_episode_mean_progress": None,
        }
    first_completion = next((row for row in rows if row["completed"] == "True"), None)
    threshold = next((row for row in rows if float(row["max_progress"]) >= 0.75), None)
    return {
        "episodes_to_first_completion": int(first_completion["episode"]) + 1 if first_completion else None,
        "environment_steps_to_first_completion": int(first_completion["environment_steps"]) if first_completion else None,
        "episodes_to_75_percent_progress": int(threshold["episode"]) + 1 if threshold else None,
        "environment_steps_to_75_percent_progress": int(threshold["environment_steps"]) if threshold else None,
        "wall_clock_seconds_to_75_percent_progress": float(threshold["elapsed_seconds"]) if threshold else None,
        "final_20_episode_mean_reward": fmean(float(row["episode_reward"]) for row in rows[-20:]),
        "final_20_episode_mean_progress": fmean(float(row["max_progress"]) for row in rows[-20:]),
    }


def generate_report(experiment_directory: Path) -> dict[str, Any]:
    training_files = sorted(experiment_directory.glob("runs/*/training_metrics.csv"))
    validation_files = sorted(experiment_directory.glob("runs/*/validation_metrics.csv"))
    evaluation_path = experiment_directory / "evaluation_metrics.csv"
    evaluation_rows = _read_csv(evaluation_path) if evaluation_path.exists() else []
    training: dict[str, Any] = {}
    model_selection: dict[str, Any] = {}
    for path in training_files:
        rows = _read_csv(path)
        training[path.parent.name] = _training_efficiency(rows)
        run_summary = path.parent / "summary.json"
        if run_summary.exists():
            value = json.loads(run_summary.read_text(encoding="utf-8"))
            model_selection[path.parent.name] = {
                "best_validation_episode": value.get("best_validation_episode"),
                "best_validation_environment_step": value.get("best_validation_environment_step"),
                "best_validation_metrics": value.get("best_validation_metrics"),
                "latest_episode": value.get("completed_episodes"),
                "latest_validation_metrics": value.get("latest_validation_metrics"),
                "final_policy_worse_than_best": value.get("final_policy_worse_than_best"),
                "best_checkpoint": value.get("best_checkpoint"),
                "latest_checkpoint": value.get("latest_checkpoint"),
            }
    evaluation_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluation_rows:
        converted = dict(row)
        for field in ("completed", "collision", "stalled"):
            converted[field] = converted[field] == "True"
        evaluation_groups[f"{row['policy']}:{row['variant']}"] .append(converted)
    evaluation = {name: aggregate(rows) for name, rows in evaluation_groups.items()}
    summary = {
        "training_efficiency": training,
        "model_selection": model_selection,
        "evaluation": evaluation,
        "progress_threshold_definition": "First completed episode with maximum ordered-gate track progress >= 0.75.",
    }
    (experiment_directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# AI Driver comparative experiment",
        "",
        "All DQN variants use equal budgets, tracks, seeds, rewards, actions, hidden layers, replay strategy, and target-network strategy. Only the observation input differs.",
        "",
        "## Evaluation results",
        "",
    ]
    sections = (
        ("Training performance", ("training", "training_robustness")),
        (
            "Development generalization",
            ("development", "held_out", "development_robustness", "held_out_robustness"),
        ),
        ("Blind final generalization", ("final_blind", "final_blind_robustness")),
    )
    for heading, split_names in sections:
        available = [
            (policy, split, splits[split])
            for policy, splits in evaluation.items()
            for split in split_names
            if split in splits
        ]
        if not available:
            continue
        lines.extend(
            [
                f"### {heading}",
                "",
                "| Policy | Mode | Episodes | Completion | Mean progress | Collision | Stall | Mean reward |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for policy, split, values in available:
            mode = "robustness" if split.endswith("_robustness") else "nominal"
            lines.append(
                f"| {policy} | {mode} | {values['episodes']} | {values['completion_rate']:.1%} | "
                f"{values['mean_track_progress']:.1%} | {values['collision_rate']:.1%} | "
                f"{values['stall_rate']:.1%} | {values['mean_episode_reward']:.2f} |"
            )
        lines.append("")
    lines.extend(["", "## Training efficiency", "", "The 75% threshold uses maximum ordered-gate track progress within an episode.", ""])
    for run, values in training.items():
        lines.append(f"- **{run}:** `{json.dumps(values)}`")
    lines.extend(
        [
            "",
            "## Best-policy selection",
            "",
            "Best checkpoints are selected only by fixed nominal-start validation on the three training tracks. Development tracks and the explicitly gated blind final circuit are excluded.",
            "",
            "| Run | Best episode | Best step | Latest episode | Final worse than best |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for run, values in model_selection.items():
        lines.append(
            f"| {run} | {values['best_validation_episode']} | "
            f"{values['best_validation_environment_step']} | {values['latest_episode']} | "
            f"{values['final_policy_worse_than_best']} |"
        )
    (experiment_directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_charts(experiment_directory, training_files, validation_files, evaluation)
    return summary


def _write_charts(
    experiment_directory: Path,
    training_files: list[Path],
    validation_files: list[Path],
    evaluation: dict[str, Any],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    charts = experiment_directory / "charts"
    charts.mkdir(exist_ok=True)
    for metric, label, filename in (
        ("episode_reward", "Episode reward", "reward-vs-steps.png"),
        ("max_progress", "Maximum track progress", "progress-vs-steps.png"),
    ):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for path in training_files:
            rows = _read_csv(path)
            x = [int(row["environment_steps"]) for row in rows]
            raw = [float(row[metric]) for row in rows]
            window = min(20, len(raw))
            smooth = [fmean(raw[max(0, index - window + 1) : index + 1]) for index in range(len(raw))]
            axis.plot(x, smooth, label=path.parent.name)
        axis.set_xlabel("Environment steps")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(charts / filename, dpi=160)
        plt.close(figure)

    labels, values = [], []
    for policy, splits in evaluation.items():
        for split in ("training", "development", "held_out", "final_blind"):
            if split in splits:
                labels.append(f"{policy}\n{split}")
                values.append(splits[split]["completion_rate"])
    if labels:
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.bar(labels, values)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Completion rate")
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(charts / "completion-rate.png", dpi=160)
        plt.close(figure)

    if validation_files:
        figure, (completion_axis, progress_axis) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for path in validation_files:
            rows = _read_csv(path)
            steps = [int(row["environment_steps"]) for row in rows]
            completion_axis.plot(steps, [float(row["completion_rate"]) for row in rows], label=path.parent.name)
            progress_axis.plot(steps, [float(row["mean_track_progress"]) for row in rows], label=path.parent.name)
        completion_axis.set_ylabel("Completion rate")
        progress_axis.set_ylabel("Mean progress")
        progress_axis.set_xlabel("Environment steps")
        for axis in (completion_axis, progress_axis):
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.25)
            axis.legend()
        figure.tight_layout()
        figure.savefig(charts / "validation-performance.png", dpi=160)
        plt.close(figure)
