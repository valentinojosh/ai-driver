from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ai_driver.app import DrivingApplication
from ai_driver.dqn import DQNAgent, DQNConfig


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
