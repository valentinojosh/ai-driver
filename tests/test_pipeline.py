from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ai_driver.dqn import DQNAgent, DQNConfig
from ai_driver.evaluation import aggregate, evaluate_agent, evaluate_policy, random_policy, write_evaluation
from ai_driver.reporting import annotate_evaluation_provenance, generate_report, normalize_training_rows
from ai_driver.runtime import DEVELOPMENT_TRACKS, FINAL_BLIND_TRACKS, TRAIN_TRACKS, ensure_evaluation_split
from ai_driver.training import TrainingConfig, best_checkpoint_path, latest_checkpoint_path, train, write_training_row
from ai_driver.validation import ensure_training_only, run_validation, validation_rank
import compare


def test_training_metric_serialization(tmp_path) -> None:
    path = tmp_path / "training.csv"
    write_training_row(path, {"episode": 2, "completed": False, "episode_reward": 1.5})
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["episode"] == "2"
    assert row["episode_reward"] == "1.5"
    assert row["completed"] == "False"


def test_resumed_training_duplicates_keep_first_equivalent_row() -> None:
    rows = [
        {"episode": "3", "episode_reward": "1.5", "elapsed_seconds": "9.0"},
        {"episode": "2", "episode_reward": "1.0", "elapsed_seconds": "8.0"},
        {"episode": "3", "episode_reward": "1.5", "elapsed_seconds": "9.4"},
    ]
    normalized = normalize_training_rows(rows)
    assert [row["episode"] for row in normalized] == ["2", "3"]
    assert normalized[1]["elapsed_seconds"] == "9.0"


def test_resumed_training_duplicates_reject_substantive_conflict() -> None:
    rows = [
        {"episode": "3", "episode_reward": "1.5", "elapsed_seconds": "9.0"},
        {"episode": "3", "episode_reward": "2.5", "elapsed_seconds": "9.4"},
    ]
    with pytest.raises(ValueError, match="Conflicting duplicate training metrics"):
        normalize_training_rows(rows)


def test_legacy_evaluation_provenance_is_derived_from_runner_order() -> None:
    config = {
        "training_seeds": [7],
        "training_tracks": ["train.json"],
        "development_tracks": [],
        "final_blind_tracks": [],
        "include_final_test": False,
        "episodes_per_track": 1,
        "robustness_episodes_per_track": 1,
    }
    rows = [
        {"policy": "dqn", "variant": variant}
        for variant in ("sensor_only", "sensor_only", "track_aware", "track_aware")
    ]
    annotated = annotate_evaluation_provenance(rows, config)
    assert [row["source_run"] for row in annotated] == [
        "sensor_only-seed-7",
        "sensor_only-seed-7",
        "track_aware-seed-7",
        "track_aware-seed-7",
    ]
    assert all(row["checkpoint_role"] == "best" for row in annotated)


def test_evaluation_aggregation_has_precise_rates() -> None:
    rows = [
        {"split": "development", "completed": True, "collision": False, "stalled": False, "max_progress": 1.0, "episode_reward": 5, "episode_steps": 10, "successful_steps": 10},
        {"split": "development", "completed": False, "collision": True, "stalled": False, "max_progress": 0.5, "episode_reward": -2, "episode_steps": 20, "successful_steps": ""},
    ]
    summary = aggregate(rows)["development"]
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
    rows = evaluate_agent(
        TRAIN_TRACKS[0],
        [TRAIN_TRACKS[0]],
        seeds=[1],
        episodes_per_track=1,
        split="training",
        max_episode_steps=2,
        source_run="track_aware-seed-1",
        training_seed=1,
    )
    assert rows
    assert calls and not any(calls)
    assert rows[0]["source_run"] == "track_aware-seed-1"
    assert rows[0]["training_seed"] == 1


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
        validation_every=1,
        device="cpu",
        dqn=dqn,
    )
    run = tmp_path / "run"
    summary = train(first, run, quiet=True)
    assert summary["environment_steps"] == 2
    assert summary["training_updates"] == 1
    assert all(str(track) not in summary["training_tracks"] for track in DEVELOPMENT_TRACKS)
    assert summary["development_tracks"] == [str(track) for track in DEVELOPMENT_TRACKS]
    assert summary["final_blind_tracks"] == [str(track) for track in FINAL_BLIND_TRACKS]
    resumed = train(TrainingConfig(**{**first.__dict__, "episodes": 2}), run, resume=True, quiet=True)
    assert resumed["completed_episodes"] == 2
    with (run / "training_metrics.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    state = json.loads((run / "checkpoint" / "latest" / "agent_state.json").read_text(encoding="utf-8"))
    assert state["training_state"]["next_episode"] == 2
    assert best_checkpoint_path(run) == run / "checkpoint" / "best"
    assert latest_checkpoint_path(run) == run / "checkpoint" / "latest"


def test_validation_is_greedy_deterministic_and_does_not_mutate_agent() -> None:
    dqn = DQNConfig(
        variant="track_aware",
        hidden_layers=(8,),
        replay_capacity=4,
        minimum_replay_size=2,
        batch_size=2,
        seed=19,
    )
    agent = DQNAgent(dqn)
    weights = [value.copy() for value in agent.online_network.get_weights()]
    before = (agent.epsilon, agent.environment_steps, agent.training_updates, agent.rng.bit_generator.state)
    first = run_validation(agent, [TRAIN_TRACKS[0]], seed=88, max_episode_steps=3)
    second = run_validation(agent, [TRAIN_TRACKS[0]], seed=88, max_episode_steps=3)
    after = (agent.epsilon, agent.environment_steps, agent.training_updates, agent.rng.bit_generator.state)
    assert first == second
    assert before == after
    assert all(np.array_equal(old, new) for old, new in zip(weights, agent.online_network.get_weights()))


@pytest.mark.parametrize("track", (DEVELOPMENT_TRACKS[0], FINAL_BLIND_TRACKS[0]))
def test_training_and_model_selection_reject_nontraining_tracks(track) -> None:
    with pytest.raises(ValueError, match="Only curated training tracks"):
        ensure_training_only([track])


def test_evaluation_split_labels_cannot_hide_final_track() -> None:
    with pytest.raises(ValueError, match="do not belong"):
        ensure_evaluation_split([FINAL_BLIND_TRACKS[0]], "development")
    ensure_evaluation_split(FINAL_BLIND_TRACKS, "final_blind")


@pytest.mark.parametrize("profile", ("smoke", "short"))
def test_ordinary_comparisons_exclude_blind_final_track(profile) -> None:
    del profile
    splits = compare.evaluation_splits()
    assert [name for name, _ in splits] == ["training", "development"]
    assert all(FINAL_BLIND_TRACKS[0] not in tracks for _, tracks in splits)


def test_explicit_final_test_opt_in_adds_blind_split() -> None:
    splits = dict(compare.evaluation_splits(include_final_test=True))
    assert splits["final_blind"] == FINAL_BLIND_TRACKS


def test_comparison_finishes_all_training_before_evaluation(tmp_path, monkeypatch) -> None:
    events = []
    episode_counts = []
    args = SimpleNamespace(
        profile="smoke",
        seeds=[7],
        evaluation_seeds=[101, 202, 303],
        robustness_seeds=[401, 402, 403, 404, 405],
        episodes_per_track=3,
        robustness_episodes_per_track=5,
        device="cpu",
        output=tmp_path,
        include_final_test=False,
        report_only=False,
    )
    monkeypatch.setattr(compare, "parse_args", lambda: args)
    monkeypatch.setattr(compare, "select_device", lambda choice: ("/CPU:0", {}))
    monkeypatch.setattr(compare, "print_device_report", lambda report: None)
    monkeypatch.setattr(
        compare,
        "profile_config",
        lambda variant, profile, seed, device: SimpleNamespace(
            variant=variant, episodes=1, max_episode_steps=2, seed=seed
        ),
    )
    monkeypatch.setattr(compare, "train", lambda config, run, resume: events.append(f"train:{config.variant}"))

    def fake_evaluate_agent(*args, **kwargs):
        events.append("evaluate")
        episode_counts.append(kwargs["episodes_per_track"])
        return []

    monkeypatch.setattr(compare, "evaluate_agent", fake_evaluate_agent)
    monkeypatch.setattr(compare, "evaluate_policy", lambda *args, **kwargs: [])
    monkeypatch.setattr(compare, "generate_report", lambda output: {})
    compare.main()
    assert events[:2] == ["train:sensor_only", "train:track_aware"]
    assert events[2:] and all(event == "evaluate" for event in events[2:])
    assert episode_counts == [3, 5, 3, 5] * 2


def test_validation_ranking_is_lexicographic() -> None:
    baseline = {
        "completion_rate": 0.5,
        "mean_track_progress": 0.8,
        "mean_episode_reward": 20.0,
        "mean_successful_completion_steps": 200.0,
    }
    faster = {**baseline, "mean_successful_completion_steps": 190.0}
    more_complete = {**baseline, "completion_rate": 0.75, "mean_episode_reward": -100.0}
    assert validation_rank(faster, max_episode_steps=750) > validation_rank(baseline, max_episode_steps=750)
    assert validation_rank(more_complete, max_episode_steps=750) > validation_rank(faster, max_episode_steps=750)


def test_training_preserves_earlier_best_when_later_validation_degrades(tmp_path, monkeypatch) -> None:
    sequence = iter(
        [
            {"completion_rate": 1.0, "mean_track_progress": 1.0, "median_track_progress": 1.0, "collision_rate": 0.0, "stall_rate": 0.0, "mean_episode_reward": 80.0, "mean_episode_length": 10.0, "mean_successful_completion_steps": 10.0, "episodes": 1},
            {"completion_rate": 0.0, "mean_track_progress": 0.2, "median_track_progress": 0.2, "collision_rate": 1.0, "stall_rate": 0.0, "mean_episode_reward": -20.0, "mean_episode_length": 2.0, "mean_successful_completion_steps": None, "episodes": 1},
        ]
    )
    monkeypatch.setattr("ai_driver.training.run_validation", lambda *args, **kwargs: next(sequence))
    dqn = DQNConfig(variant="sensor_only", hidden_layers=(8,), replay_capacity=8, minimum_replay_size=2, batch_size=2, seed=3)
    config = TrainingConfig(variant="sensor_only", tracks=(TRAIN_TRACKS[0],), episodes=2, max_episode_steps=2, seed=3, checkpoint_every=1, validation_every=1, device="cpu", dqn=dqn)
    run = tmp_path / "degradation"
    summary = train(config, run, quiet=True)
    assert summary["best_validation_episode"] == 1
    assert summary["final_policy_worse_than_best"] is True
    assert DQNAgent.policy_state(best_checkpoint_path(run))["selected_at_episode"] == 1
    assert DQNAgent.training_state(latest_checkpoint_path(run))["next_episode"] == 2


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
    assert "does not need to complete" in summary["progress_threshold_definition"]
    assert (tmp_path / "comparison.md").exists()
    assert "Blind final generalization" not in (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert (tmp_path / "charts" / "reward-vs-steps.png").exists()
