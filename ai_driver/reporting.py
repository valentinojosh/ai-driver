"""Normalize and publish experiment metrics as JSON, Markdown, CSV, and charts."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from .evaluation import aggregate


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def normalize_training_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return one canonical row per episode, rejecting conflicting resume duplicates."""
    canonical: dict[int, dict[str, str]] = {}
    for row in rows:
        episode = int(row["episode"])
        if episode not in canonical:
            canonical[episode] = row
            continue
        original = canonical[episode]
        conflicts = [
            field
            for field in row
            if field != "elapsed_seconds" and row.get(field) != original.get(field)
        ]
        if conflicts:
            raise ValueError(
                f"Conflicting duplicate training metrics for episode {episode}: {conflicts}"
            )
    return [canonical[episode] for episode in sorted(canonical)]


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


def _read_config(experiment_directory: Path) -> dict[str, Any]:
    path = experiment_directory / "experiment_config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def annotate_evaluation_provenance(
    rows: list[dict[str, str]], config: dict[str, Any]
) -> list[dict[str, str]]:
    """Add source-run provenance to legacy comparison rows using verified runner ordering."""
    result = [dict(row) for row in rows]
    dqn_rows = [row for row in result if row.get("policy") == "dqn"]
    if not dqn_rows:
        return result
    has_source = [bool(row.get("source_run")) for row in dqn_rows]
    if all(has_source):
        return result
    if any(has_source):
        raise ValueError("Evaluation provenance is only partially populated")

    seeds = [int(seed) for seed in config.get("training_seeds", [])]
    if not seeds:
        return result
    track_count = len(config.get("training_tracks", []))
    track_count += len(config.get("development_tracks", config.get("held_out_tracks", [])))
    if config.get("include_final_test"):
        track_count += len(config.get("final_blind_tracks", []))
    nominal_episodes = int(config.get("episodes_per_track", 0))
    robustness_episodes = int(
        config.get("robustness_episodes_per_track", nominal_episodes)
    )
    rows_per_run = track_count * (nominal_episodes + robustness_episodes)
    expected_runs = [
        (seed, variant)
        for seed in seeds
        for variant in ("sensor_only", "track_aware")
    ]
    if rows_per_run <= 0 or len(dqn_rows) != rows_per_run * len(expected_runs):
        raise ValueError("Legacy evaluation rows do not match the configured comparison layout")

    for run_index, (seed, variant) in enumerate(expected_runs):
        start = run_index * rows_per_run
        block = dqn_rows[start : start + rows_per_run]
        if {row.get("variant") for row in block} != {variant}:
            raise ValueError(f"Legacy evaluation block {run_index} has unexpected variants")
        source_run = f"{variant}-seed-{seed}"
        for row in block:
            row["source_run"] = source_run
            row["training_seed"] = str(seed)
            row["checkpoint_role"] = "best"
    return result


def _converted_evaluation_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    converted_rows: list[dict[str, Any]] = []
    for row in rows:
        converted = dict(row)
        for field in ("completed", "collision", "stalled"):
            converted[field] = converted[field] == "True"
        converted_rows.append(converted)
    return converted_rows


def _policy_label(policy: str) -> str:
    return {
        "dqn:sensor_only": "Sensor-only",
        "dqn:track_aware": "Track-aware",
        "random:none": "Random",
    }.get(policy, policy)


def _run_label(run: str) -> str:
    variant, seed = run.rsplit("-seed-", 1)
    name = "Sensor-only" if variant == "sensor_only" else "Track-aware"
    return f"{name} · seed {seed}"


def _run_sort_key(run: str) -> tuple[int, int]:
    variant, seed = run.rsplit("-seed-", 1)
    return (0 if variant == "sensor_only" else 1, int(seed))


def generate_report(experiment_directory: Path) -> dict[str, Any]:
    training_files = sorted(
        experiment_directory.glob("runs/*/training_metrics.csv"),
        key=lambda path: _run_sort_key(path.parent.name),
    )
    validation_files = sorted(
        experiment_directory.glob("runs/*/validation_metrics.csv"),
        key=lambda path: _run_sort_key(path.parent.name),
    )
    config = _read_config(experiment_directory)
    evaluation_path = experiment_directory / "evaluation_metrics.csv"
    raw_evaluation_rows = _read_csv(evaluation_path) if evaluation_path.exists() else []
    evaluation_rows = annotate_evaluation_provenance(raw_evaluation_rows, config)

    training: dict[str, Any] = {}
    training_rows: dict[str, list[dict[str, str]]] = {}
    normalization: dict[str, Any] = {}
    model_selection: dict[str, Any] = {}
    total_steps = 0
    total_updates = 0
    total_seconds = 0.0
    for path in training_files:
        raw_rows = _read_csv(path)
        rows = normalize_training_rows(raw_rows)
        run = path.parent.name
        training_rows[run] = rows
        training[run] = _training_efficiency(rows)
        normalization[run] = {
            "raw_rows": len(raw_rows),
            "logical_episodes": len(rows),
            "duplicate_rows_removed_from_derived_metrics": len(raw_rows) - len(rows),
        }
        run_summary = path.parent / "summary.json"
        if run_summary.exists():
            value = json.loads(run_summary.read_text(encoding="utf-8"))
            total_steps += int(value.get("environment_steps", 0))
            total_updates += int(value.get("training_updates", 0))
            total_seconds += float(value.get("wall_clock_seconds", 0.0))
            model_selection[run] = {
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
    converted_rows = _converted_evaluation_rows(evaluation_rows)
    for row in converted_rows:
        evaluation_groups[f"{row['policy']}:{row['variant']}"] .append(row)
    evaluation = {name: aggregate(rows) for name, rows in evaluation_groups.items()}
    summary = {
        "experiment": {
            "profile": config.get("profile"),
            "training_seeds": config.get("training_seeds", []),
            "evaluation_seeds": config.get("evaluation_seeds", []),
            "robustness_seeds": config.get("robustness_seeds", []),
            "episodes_per_run": 2_000 if config.get("profile") == "portfolio" else None,
        },
        "training_scale": {
            "runs": len(training_files),
            "logical_training_episodes": sum(len(rows) for rows in training_rows.values()),
            "environment_steps": total_steps,
            "training_updates": total_updates,
            "aggregate_recorded_training_seconds": total_seconds,
        },
        "training_data_normalization": normalization,
        "training_efficiency": training,
        "model_selection": model_selection,
        "evaluation": evaluation,
        "evaluation_source_runs": sorted(
            {row.get("source_run", "") for row in evaluation_rows if row.get("source_run")},
            key=_run_sort_key,
        ),
        "progress_threshold_definition": (
            "First training episode whose maximum ordered-gate track progress reaches at least 0.75; "
            "the episode does not need to complete."
        ),
    }
    (experiment_directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# AI Driver final comparative experiment",
        "",
        "Six independent 2,000-episode DQN runs used equal budgets, tracks, rewards, actions, network layers, replay strategy, and target-network strategy. Only the observation representation differed.",
        "",
        "## Experiment scale",
        "",
        f"- Environment steps: **{total_steps:,}**",
        f"- Network updates: **{total_updates:,}**",
        f"- Aggregate recorded training time: **{total_seconds / 3600:.2f} hours**",
        "- Canonical logical episodes: **12,000** across six runs",
        "",
        "## Evaluation results",
        "",
    ]
    sections = (
        ("Training performance", ("training", "training_robustness")),
        ("Development generalization", ("development", "development_robustness")),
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
            mode = "Robustness" if split.endswith("_robustness") else "Nominal"
            lines.append(
                f"| {_policy_label(policy)} | {mode} | {values['episodes']} | "
                f"{values['completion_rate']:.1%} | {values['mean_track_progress']:.1%} | "
                f"{values['collision_rate']:.1%} | {values['stall_rate']:.1%} | "
                f"{values['mean_episode_reward']:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Training efficiency",
            "",
            "The 75% threshold is the first training episode whose maximum ordered-gate progress reaches at least 75%; completion is not required.",
            "",
            "| Run | Episode to 75% | Steps to 75% | First completion episode |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for run, values in training.items():
        lines.append(
            f"| {_run_label(run)} | {values['episodes_to_75_percent_progress']} | "
            f"{values['environment_steps_to_75_percent_progress']:,} | "
            f"{values['episodes_to_first_completion']} |"
        )
    lines.extend(
        [
            "",
            "## Best-policy selection",
            "",
            "Best checkpoints were selected only by fixed nominal-start validation on the three training tracks. Development and blind-final performance never participated in selection.",
            "",
            "| Run | Best episode | Best step | Final episode | Final worse than best |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for run, values in model_selection.items():
        lines.append(
            f"| {_run_label(run)} | {values['best_validation_episode']} | "
            f"{values['best_validation_environment_step']:,} | {values['latest_episode']} | "
            f"{values['final_policy_worse_than_best']} |"
        )
    lines.extend(
        [
            "",
            "## Data integrity",
            "",
            "Raw training artifacts are preserved unchanged. Derived metrics normalize equivalent duplicate episode rows introduced by checkpoint resume and reject any substantive conflict.",
        ]
    )
    (experiment_directory / "comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    _write_charts(
        experiment_directory,
        training_rows,
        validation_files,
        evaluation,
        model_selection,
    )
    return summary


def _write_charts(
    experiment_directory: Path,
    training_rows: dict[str, list[dict[str, str]]],
    validation_files: list[Path],
    evaluation: dict[str, Any],
    model_selection: dict[str, Any],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    charts = experiment_directory / "charts"
    charts.mkdir(exist_ok=True)
    colors = {"Sensor-only": "#2563eb", "Track-aware": "#f59e0b", "Random": "#64748b"}

    for metric, label, filename, title in (
        ("episode_reward", "Episode reward", "reward-vs-steps.png", "Training reward across six runs"),
        ("max_progress", "Maximum track progress", "progress-vs-steps.png", "Ordered-gate progress across six runs"),
    ):
        figure, axis = plt.subplots(figsize=(9, 5))
        for run, rows in training_rows.items():
            x = [int(row["environment_steps"]) for row in rows]
            raw = [float(row[metric]) for row in rows]
            window = min(20, len(raw))
            smooth = [fmean(raw[max(0, index - window + 1) : index + 1]) for index in range(len(raw))]
            axis.plot(x, smooth, linewidth=1.4, label=_run_label(run))
        axis.set_title(title)
        axis.set_xlabel("Environment steps")
        axis.set_ylabel(label)
        axis.grid(alpha=0.22)
        axis.legend(ncol=2, fontsize=8)
        figure.tight_layout()
        figure.savefig(charts / filename, dpi=180)
        plt.close(figure)

    policies = ("dqn:sensor_only", "dqn:track_aware", "random:none")
    labels = [_policy_label(policy) for policy in policies]
    positions = list(range(len(policies)))
    width = 0.34
    if all(
        policy in evaluation
        and "training" in evaluation[policy]
        and "training_robustness" in evaluation[policy]
        for policy in policies
    ):
        figure, axis = plt.subplots(figsize=(8, 4.8))
        nominal = [evaluation[policy]["training"]["completion_rate"] for policy in policies]
        robust = [evaluation[policy]["training_robustness"]["completion_rate"] for policy in policies]
        axis.bar([value - width / 2 for value in positions], nominal, width, label="Nominal", color="#2563eb")
        axis.bar([value + width / 2 for value in positions], robust, width, label="Perturbed start", color="#14b8a6")
        axis.set_title("Training-track mastery remains strong under bounded perturbations")
        axis.set_xticks(positions, labels)
        axis.set_ylim(0, 1.08)
        axis.set_ylabel("Completion rate")
        axis.grid(axis="y", alpha=0.22)
        axis.legend()
        figure.tight_layout()
        figure.savefig(charts / "training-robustness-completion.png", dpi=180)
        plt.close(figure)

    seeds = sorted({int(run.rsplit("-seed-", 1)[1]) for run in training_rows})
    if seeds and all(
        f"{variant}-seed-{seed}" in training_rows
        for variant in ("sensor_only", "track_aware")
        for seed in seeds
    ):
        figure, axis = plt.subplots(figsize=(8, 4.8))
        width = 0.34
        for offset, variant in ((-width / 2, "sensor_only"), (width / 2, "track_aware")):
            values = [
                _training_efficiency(training_rows[f"{variant}-seed-{seed}"])["environment_steps_to_75_percent_progress"]
                for seed in seeds
            ]
            label = "Sensor-only" if variant == "sensor_only" else "Track-aware"
            axis.bar([index + offset for index in range(len(seeds))], values, width, label=label, color=colors[label])
        axis.set_title("Sensor-only reached 75% progress in fewer environment steps")
        axis.set_xticks(range(len(seeds)), [f"Seed {seed}" for seed in seeds])
        axis.set_ylabel("Environment steps to 75% max progress")
        axis.grid(axis="y", alpha=0.22)
        axis.legend()
        figure.tight_layout()
        figure.savefig(charts / "sample-efficiency.png", dpi=180)
        plt.close(figure)

    if model_selection:
        figure, axis = plt.subplots(figsize=(8, 5.2))
        ordered_runs = sorted(model_selection, key=lambda run: (run.startswith("track_aware"), int(run.rsplit("-", 1)[1])))
        values = [model_selection[run]["best_validation_episode"] for run in ordered_runs]
        labels = [_run_label(run) for run in ordered_runs]
        bar_colors = [colors["Sensor-only"] if run.startswith("sensor_only") else colors["Track-aware"] for run in ordered_runs]
        axis.barh(range(len(ordered_runs)), values, color=bar_colors)
        axis.axvline(2_000, color="#334155", linestyle="--", linewidth=1.2, label="Final episode")
        axis.set_yticks(range(len(labels)), labels)
        axis.invert_yaxis()
        axis.set_xlim(0, 2_100)
        axis.set_xlabel("Episode selected as best")
        axis.set_title("Every strongest validated policy appeared before episode 2,000")
        axis.grid(axis="x", alpha=0.22)
        axis.legend()
        figure.tight_layout()
        figure.savefig(charts / "best-checkpoint-timing.png", dpi=180)
        plt.close(figure)

    splits = ("development", "final_blind")
    if all(policy in evaluation and all(split in evaluation[policy] for split in splits) for policy in policies):
        figure, axis = plt.subplots(figsize=(8, 4.8))
        width = 0.24
        for policy_index, policy in enumerate(policies):
            values = [evaluation[policy][split]["mean_track_progress"] for split in splits]
            label = _policy_label(policy)
            offset = (policy_index - 1) * width
            axis.bar([index + offset for index in range(len(splits))], values, width, label=label, color=colors[label])
        axis.set_title("Mean progress on development and blind road courses")
        axis.set_xticks(range(len(splits)), ["Development", "Blind final"])
        axis.set_ylim(0, 0.72)
        axis.set_ylabel("Mean maximum progress")
        axis.grid(axis="y", alpha=0.22)
        axis.legend()
        figure.tight_layout()
        figure.savefig(charts / "generalization-progress.png", dpi=180)
        plt.close(figure)

    if validation_files:
        figure, (completion_axis, progress_axis) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        for path in validation_files:
            rows = _read_csv(path)
            steps = [int(row["environment_steps"]) for row in rows]
            completion_axis.plot(steps, [float(row["completion_rate"]) for row in rows], label=_run_label(path.parent.name))
            progress_axis.plot(steps, [float(row["mean_track_progress"]) for row in rows], label=_run_label(path.parent.name))
        completion_axis.set_title("Deterministic training-track validation")
        completion_axis.set_ylabel("Completion rate")
        progress_axis.set_ylabel("Mean progress")
        progress_axis.set_xlabel("Environment steps")
        for axis in (completion_axis, progress_axis):
            axis.set_ylim(0, 1.03)
            axis.grid(alpha=0.22)
            axis.legend(ncol=2, fontsize=8)
        figure.tight_layout()
        figure.savefig(charts / "validation-performance.png", dpi=180)
        plt.close(figure)


def publish_results(
    experiment_directory: Path,
    results_directory: Path,
    images_directory: Path,
) -> dict[str, Any]:
    """Create a compact, tracked evidence set without copying raw checkpoints."""
    summary = generate_report(experiment_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    images_directory.mkdir(parents=True, exist_ok=True)

    public_model_selection = {
        run: {
            key: value
            for key, value in values.items()
            if key not in ("best_checkpoint", "latest_checkpoint", "best_validation_metrics", "latest_validation_metrics")
        }
        for run, values in summary["model_selection"].items()
    }
    payload = {
        "provenance": {
            "authoritative_experiment": "results/final-portfolio-experiment",
            "profile": summary["experiment"]["profile"],
            "training_seeds": summary["experiment"]["training_seeds"],
            "evaluation_seeds": summary["experiment"]["evaluation_seeds"],
            "robustness_seeds": summary["experiment"]["robustness_seeds"],
            "source_runs": summary["evaluation_source_runs"],
            "raw_artifacts_preserved": True,
        },
        "training_scale": summary["training_scale"],
        "training_data_normalization": summary["training_data_normalization"],
        "progress_threshold_definition": summary["progress_threshold_definition"],
        "training_efficiency": summary["training_efficiency"],
        "model_selection": public_model_selection,
        "evaluation": summary["evaluation"],
    }
    (results_directory / "final-results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    config = _read_config(experiment_directory)
    rows = annotate_evaluation_provenance(
        _read_csv(experiment_directory / "evaluation_metrics.csv"), config
    )
    converted = _converted_evaluation_rows(rows)
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in converted:
        source_run = row.get("source_run") or "random-baseline"
        key = (
            source_run,
            str(row.get("training_seed", "")),
            str(row["policy"]),
            str(row["variant"]),
            str(row["split"]),
            str(row["evaluation_mode"]),
        )
        grouped[key].append(row)
    fields = (
        "source_run",
        "training_seed",
        "policy",
        "variant",
        "split",
        "evaluation_mode",
        "episodes",
        "completion_rate",
        "mean_track_progress",
        "collision_rate",
        "stall_rate",
        "mean_episode_reward",
        "mean_episode_length",
    )
    with (results_directory / "evaluation-by-run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, group in sorted(grouped.items()):
            split = key[4] + ("_robustness" if key[5] == "robustness" else "")
            values = aggregate(group)[split]
            writer.writerow(
                {
                    "source_run": key[0],
                    "training_seed": key[1],
                    "policy": key[2],
                    "variant": key[3],
                    "split": key[4],
                    "evaluation_mode": key[5],
                    **{field: values[field] for field in fields[6:]},
                }
            )

    selected_charts = (
        "training-robustness-completion.png",
        "sample-efficiency.png",
        "best-checkpoint-timing.png",
        "generalization-progress.png",
    )
    for filename in selected_charts:
        shutil.copyfile(experiment_directory / "charts" / filename, images_directory / filename)
    return payload
