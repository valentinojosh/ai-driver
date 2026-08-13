from __future__ import annotations

import numpy as np
import pytest

from ai_driver.environment import DrivingEnv
from ai_driver.track import Gate, TrackData
from ai_driver.vehicle import Control, VehicleConfig, VehicleState


def make_track(*, boundaries=None, finish_x=450.0, checkpoint_x=None) -> TrackData:
    checkpoints = [] if checkpoint_x is None else [Gate((checkpoint_x, 20), (checkpoint_x, 180))]
    return TrackData(
        identifier="test",
        name="Test",
        width=500,
        height=200,
        boundaries=boundaries or [],
        start=(50, 100),
        start_heading=0,
        checkpoints=checkpoints,
        finish=Gate((finish_x, 20), (finish_x, 180)),
    )


def test_reset_and_step_are_deterministic() -> None:
    first = DrivingEnv(make_track())
    second = DrivingEnv(make_track())
    first_observation, first_info = first.reset(seed=7)
    second_observation, second_info = second.reset(seed=7)
    assert np.array_equal(first_observation, second_observation)
    assert first_info == second_info
    for action in [1, 1, 0, 2, 3]:
        first_result = first.step(action)
        second_result = second.step(action)
        assert np.array_equal(first_result[0], second_result[0])
        assert first_result[1:] == second_result[1:]


def test_observation_is_compact_and_normalized() -> None:
    env = DrivingEnv(make_track())
    observation, _ = env.reset()
    assert observation.shape == (11,)
    assert observation.dtype == np.float32
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_forward_actions_use_shared_physics() -> None:
    env = DrivingEnv(make_track())
    env.reset()
    before = env.state
    env.step(1)
    assert env.state.speed > before.speed
    assert env.state.x > before.x


def test_substeps_prevent_tunneling_through_wall() -> None:
    config = VehicleConfig(
        acceleration=0,
        friction=0,
        maximum_speed=1000,
        length=10,
        width=10,
        maximum_substep_distance=2,
    )
    env = DrivingEnv(
        make_track(boundaries=[[(100, 0), (100, 200)]]),
        dt=0.2,
        vehicle_config=config,
    )
    env.reset()
    env.state = VehicleState(50, 100, 0, 600)
    _, reward, terminated, _, info = env.step_control(Control(throttle=1))
    assert terminated
    assert info["collision"]
    assert env.state.x < 100
    assert reward < 0


def test_environment_bounds_terminate_episode() -> None:
    config = VehicleConfig(acceleration=0, friction=0, maximum_speed=1000, length=10, width=10)
    env = DrivingEnv(make_track(), dt=0.2, vehicle_config=config)
    env.reset()
    env.state = VehicleState(480, 100, 0, 200)
    _, _, terminated, _, info = env.step_control(Control())
    assert terminated
    assert info["collision"]


def test_checkpoint_and_completion_rewards_are_explicit() -> None:
    checkpoint_env = DrivingEnv(make_track(finish_x=180, checkpoint_x=100), dt=0.1)
    checkpoint_env.reset()
    checkpoint_env.state = VehicleState(95, 100, 0, 100)
    _, reward, terminated, _, info = checkpoint_env.step_control(Control())
    assert info["checkpoint_crossed"]
    assert not terminated
    assert reward > checkpoint_env.rewards.checkpoint_bonus

    finish_env = DrivingEnv(make_track(finish_x=100), dt=0.1)
    finish_env.reset()
    finish_env.state = VehicleState(95, 100, 0, 100)
    _, reward, terminated, _, info = finish_env.step_control(Control())
    assert terminated
    assert info["completed"]
    assert reward > finish_env.rewards.completion_bonus


def test_stalled_episode_is_truncated() -> None:
    env = DrivingEnv(make_track(), stall_steps=2)
    env.reset()
    env.step(3)
    _, reward, terminated, truncated, _ = env.step(3)
    assert not terminated
    assert truncated
    assert reward <= env.rewards.stalled_penalty


def test_finished_episode_requires_reset() -> None:
    env = DrivingEnv(make_track(), stall_steps=1)
    env.reset()
    env.step(3)
    with pytest.raises(RuntimeError, match="call reset"):
        env.step(3)
