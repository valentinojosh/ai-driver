from __future__ import annotations

import pytest

pytest.importorskip("tensorflow")

from ai_driver.environment import DrivingEnv
from ai_driver.evaluation import evaluate_policy, random_policy
from ai_driver.runtime import CURATED_TRACKS, DEVELOPMENT_TRACKS, TRAIN_TRACKS
from ai_driver.scenarios import robustness_scenario
from ai_driver.track import Gate, TrackData


def scenario_signature(row):
    return tuple(
        row[field]
        for field in (
            "scenario_seed",
            "initial_x",
            "initial_y",
            "longitudinal_offset",
            "lateral_offset",
            "initial_heading",
            "heading_offset",
        )
    )


def test_robustness_scenarios_are_reproducible_and_vary_by_seed() -> None:
    env = DrivingEnv(TRAIN_TRACKS[0])
    first = robustness_scenario(env, 123)
    repeat = robustness_scenario(env, 123)
    different = robustness_scenario(env, 124)
    assert first == repeat
    assert first != different


def test_robustness_starts_are_collision_free_on_all_curated_tracks() -> None:
    for path in CURATED_TRACKS:
        env = DrivingEnv(path)
        for seed in (401, 402, 403):
            scenario = robustness_scenario(env, seed)
            assert abs(scenario.longitudinal_offset) <= 10.0
            assert abs(scenario.lateral_offset) <= 20.0
            assert abs(scenario.heading_offset) <= 5.0
            assert not env.pose_collides(scenario.state)
            observation, info = env.reset(seed=seed, initial_state=scenario.state)
            assert observation.shape == (11,)
            assert info["checkpoint_index"] == 0


def test_all_policies_receive_identical_robustness_starts() -> None:
    kwargs = {
        "tracks": [DEVELOPMENT_TRACKS[0]],
        "seeds": [501, 502],
        "episodes_per_track": 2,
        "split": "development",
        "max_episode_steps": 2,
        "robustness": True,
    }
    sensor = evaluate_policy(lambda observation: 3, policy="dqn", variant="sensor_only", **kwargs)
    track_aware = evaluate_policy(lambda observation: 3, policy="dqn", variant="track_aware", **kwargs)
    random = evaluate_policy(
        random_policy(99), policy="random", variant="none", random_policy_seed=99, **kwargs
    )
    assert [scenario_signature(row) for row in sensor] == [scenario_signature(row) for row in track_aware]
    assert [scenario_signature(row) for row in sensor] == [scenario_signature(row) for row in random]
    assert all(row["evaluation_mode"] == "robustness" for row in sensor + track_aware + random)


def test_successful_steps_convert_to_simulated_seconds() -> None:
    track = TrackData(
        identifier="quick",
        name="Quick",
        width=500,
        height=200,
        boundaries=[],
        start=(50, 100),
        start_heading=0,
        finish=Gate((55, 20), (55, 180)),
    )
    rows = evaluate_policy(
        lambda observation: 1,
        [track],
        seeds=[1],
        episodes_per_track=1,
        policy="test",
        variant="none",
        split="training",
        max_episode_steps=20,
    )
    assert rows[0]["completed"] is True
    assert rows[0]["simulated_completion_seconds"] == pytest.approx(rows[0]["successful_steps"] / 30.0)
