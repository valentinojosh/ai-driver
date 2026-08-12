from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ai_driver.dqn import DQNConfig
from ai_driver.evaluation import aggregate, evaluate_agent, evaluate_policy, random_policy, write_evaluation
from ai_driver.reporting import generate_report
from ai_driver.runtime import HELD_OUT_TRACKS, TRAIN_TRACKS
from ai_driver.training import TrainingConfig, train, write_training_row


def test_training_metric_serialization(tmp_path) -> None:
    path = tmp_path / "training.csv"
    write_training_row(path, {"episode": 2, "completed": False, "episode_reward": 1.5})
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["episode"] == "2"
    assert row["episode_reward"] == "1.5"
    assert row["completed"] == "False"


def test_evaluation_aggregation_has_precise_rates() -> None:
    rows = [
        {"split": "held_out", "completed": True, "collision": False, "stalled": False, "max_progress": 1.0, "episode_reward": 5, "episode_steps": 10, "successful_steps": 10},
        {"split": "held_out", "completed": False, "collision": True, "stalled": False, "max_progress": 0.5, "episode_reward": -2, "episode_steps": 20, "successful_steps": ""},
    ]
    summary = aggregate(rows)["held_out"]
    assert summary["completion_rate"] == 0.5
    assert summary["mean_track_progress"] == 0.75
    assert summary["collision_rate"] == 0.5
    assert summary["mean_successful_completion_steps"] == 10


def test_random_baseline_is_seeded_and_writes_outputs(tmp_path) -> None:
    first = evaluate_policy(random_policy(13), [TRAIN_TRACKS[0]], seeds=[13], episodes_per_track=1, policy="random", variant="none", split="training", max_episode_steps=5)
    second = evaluate_policy(random_policy(13), [TRAIN_TRACKS[0]], seeds=[13], episodes_per_track=1, policy="random", variant="none", split="training", max_episode_steps=5)
    assert first == second
    summary = write_evaluation(tmp_path, first)
    assert (tmp_path / "evaluation_metrics.csv").exists()
    assert (tmp_path / "summary.json").exists()
    assert "random:none" in summary["policies"]


def test_evaluate_agent_disables_exploration(monkeypatch) -> None:
    calls = []

    class FakeAgent:
        variant = "track_aware"

        def act(self, observation, *, explore=True):
            calls.append(explore)
            return 3

    monkeypatch.setattr("ai_driver.evaluation.DQNAgent.load", lambda *args, **kwargs: FakeAgent())
    rows = evaluate_agent(TRAIN_TRACKS[0], [TRAIN_TRACKS[0]], seeds=[1], episodes_per_track=1, split="training", max_episode_steps=2)
    assert rows
    assert calls and not any(calls)


def test_headless_training_and_resume_write_metrics(tmp_path) -> None:
    dqn = DQNConfig(
        variant="sensor_only",
        hidden_layers=(8, 8),
        replay_capacity=8,
        minimum_replay_size=2,
        batch_size=2,
        target_sync_interval=1,
        seed=5,
    )
    first = TrainingConfig(
        variant="sensor_only",
        tracks=(TRAIN_TRACKS[0],),
        episodes=1,
        max_episode_steps=2,
        seed=5,
        checkpoint_every=1,
        device="cpu",
        dqn=dqn,
    )
    run = tmp_path / "run"
    summary = train(first, run, quiet=True)
    assert summary["environment_steps"] == 2
    assert summary["training_updates"] == 1
    assert all(str(track) not in summary["training_tracks"] for track in HELD_OUT_TRACKS)
    assert summary["held_out_tracks"] == [str(track) for track in HELD_OUT_TRACKS]
    resumed = train(TrainingConfig(**{**first.__dict__, "episodes": 2}), run, resume=True, quiet=True)
    assert resumed["completed_episodes"] == 2
    with (run / "training_metrics.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    state = json.loads((run / "checkpoint" / "agent_state.json").read_text(encoding="utf-8"))
    assert state["training_state"]["next_episode"] == 2


def test_comparison_report_generation(tmp_path) -> None:
    run = tmp_path / "runs" / "sensor_only-seed-7"
    run.mkdir(parents=True)
    write_training_row(
        run / "training_metrics.csv",
        {
            "episode": 0,
            "environment_steps": 10,
            "episode_reward": 1.0,
            "max_progress": 0.8,
            "elapsed_seconds": 2.0,
            "completed": False,
        },
    )
    rows = evaluate_policy(
        random_policy(9),
        [TRAIN_TRACKS[0]],
        seeds=[9],
        episodes_per_track=1,
        policy="random",
        variant="none",
        split="training",
        max_episode_steps=2,
    )
    write_evaluation(tmp_path, rows)
    summary = generate_report(tmp_path)
    assert summary["training_efficiency"]["sensor_only-seed-7"]["episodes_to_75_percent_progress"] == 1
    assert (tmp_path / "comparison.md").exists()
    assert (tmp_path / "charts" / "reward-vs-steps.png").exists()
