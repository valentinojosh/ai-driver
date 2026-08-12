from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ai_driver.app import DrivingApplication
from ai_driver.dqn import DQNAgent, DQNConfig
from ai_driver.environment import DrivingEnv
from ai_driver.runtime import FINAL_BLIND_TRACKS, TRAIN_TRACKS
from main import ensure_playback_allowed


def test_playback_loader_uses_deterministic_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint"
    DQNAgent(
        DQNConfig(
            variant="sensor_only",
            hidden_layers=(8,),
            replay_capacity=2,
            minimum_replay_size=1,
            batch_size=1,
        )
    ).save(checkpoint)
    loaded = DrivingApplication._load_agent(checkpoint)
    observation = np.zeros(11, dtype=np.float32)
    assert loaded.variant == "sensor_only"
    assert loaded.epsilon == 0.0
    assert loaded.act(observation, explore=False) == loaded.act(observation, explore=False)


def test_playback_initializes_requested_robustness_scenario() -> None:
    application = DrivingApplication.__new__(DrivingApplication)
    application.env = DrivingEnv(TRAIN_TRACKS[0])
    application.robustness = True
    application.scenario_seed = 731
    observation, _ = application._reset_environment()
    assert observation.shape == (11,)
    assert application.scenario.seed == 731
    assert application.scenario.position_offset > 0.0
    assert not application.env.pose_collides(application.env.state)


def test_blind_final_playback_requires_explicit_opt_in(tmp_path) -> None:
    track = FINAL_BLIND_TRACKS[0]
    model = tmp_path / "placeholder-checkpoint"
    with pytest.raises(SystemExit, match="requires --include-final-test"):
        ensure_playback_allowed(track, model, False)
    ensure_playback_allowed(track, model, True)
