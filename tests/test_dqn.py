from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from ai_driver.dqn import DQNAgent, DQNConfig, ReplayBuffer, project_observation


def small_config(variant="track_aware", **overrides) -> DQNConfig:
    values = {
        "variant": variant,
        "hidden_layers": (8, 8),
        "replay_capacity": 8,
        "minimum_replay_size": 2,
        "batch_size": 2,
        "target_sync_interval": 2,
        "seed": 11,
    }
    values.update(overrides)
    return DQNConfig(**values)


def transition(value: float = 0.0) -> tuple[np.ndarray, int, float, np.ndarray, bool]:
    state = np.full(11, value, dtype=np.float32)
    return state, 1, 1.0, state + 0.1, False


def test_observation_variants_have_controlled_dimensions() -> None:
    observation = np.arange(11, dtype=np.float32) / 11
    assert project_observation(observation, "sensor_only").shape == (9,)
    assert project_observation(observation, "track_aware").shape == (11,)
    assert np.array_equal(project_observation(observation, "sensor_only"), observation[:9])


def test_replay_buffer_enforces_capacity_and_samples() -> None:
    replay = ReplayBuffer(capacity=3, observation_size=2, seed=3)
    for index in range(5):
        state = np.asarray([index, index], dtype=np.float32)
        replay.add(state, index % 2, float(index), state + 1, False)
    assert len(replay) == 3
    states, actions, rewards, next_states, dones = replay.sample(2)
    assert states.shape == next_states.shape == (2, 2)
    assert actions.shape == rewards.shape == dones.shape == (2,)


@pytest.mark.parametrize("variant,size", [("sensor_only", 9), ("track_aware", 11)])
def test_network_output_dimensions(variant: str, size: int) -> None:
    agent = DQNAgent(small_config(variant))
    output = agent.online_network(np.zeros((1, size), dtype=np.float32), training=False)
    assert output.shape == (1, 5)


def test_target_sync_and_training_update_change_weights() -> None:
    agent = DQNAgent(small_config())
    original = [weight.copy() for weight in agent.online_network.get_weights()]
    agent.remember(*transition(0.0))
    agent.remember(*transition(0.5))
    loss = agent.train_step()
    assert loss is not None and np.isfinite(loss)
    assert any(not np.array_equal(before, after) for before, after in zip(original, agent.online_network.get_weights()))
    agent.sync_target_network()
    for online, target in zip(agent.online_network.get_weights(), agent.target_network.get_weights()):
        assert np.array_equal(online, target)


def test_epsilon_exploration_and_deterministic_inference() -> None:
    agent = DQNAgent(small_config(epsilon_start=1.0, epsilon_decay=0.5, epsilon_minimum=0.1))
    observation = np.zeros(11, dtype=np.float32)
    deterministic = [agent.act(observation, explore=False) for _ in range(4)]
    assert len(set(deterministic)) == 1
    agent.remember(*transition(0.0))
    agent.remember(*transition(0.5))
    agent.train_step()
    assert agent.epsilon == pytest.approx(0.5)


def test_save_load_preserves_inference_and_resume_state(tmp_path) -> None:
    agent = DQNAgent(small_config("sensor_only"))
    agent.remember(*transition(0.0))
    agent.remember(*transition(0.5))
    agent.train_step()
    observation = np.linspace(0, 1, 11, dtype=np.float32)
    expected = agent.act(observation, explore=False)
    checkpoint = agent.save(tmp_path / "checkpoint", training_state={"next_episode": 3})
    loaded = DQNAgent.load(checkpoint, epsilon=0.0)
    assert loaded.act(observation, explore=False) == expected
    assert loaded.variant == "sensor_only"
    assert len(loaded.replay) == 2
    assert int(loaded.optimizer.iterations.numpy()) == agent.training_updates
    assert DQNAgent.training_state(checkpoint)["next_episode"] == 3


def test_inference_policy_checkpoint_is_distinct_from_resumable_state(tmp_path) -> None:
    agent = DQNAgent(small_config("sensor_only"))
    agent.remember(*transition(0.0))
    latest = agent.save(tmp_path / "latest", training_state={"next_episode": 2})
    best = agent.save_policy(tmp_path / "best", policy_state={"selected_at_episode": 1})
    assert (latest / "replay.npz").exists()
    assert not (best / "replay.npz").exists()
    assert DQNAgent.training_state(latest)["next_episode"] == 2
    assert DQNAgent.policy_state(best)["selected_at_episode"] == 1
    loaded = DQNAgent.load(best, epsilon=0.0, resume_training=False)
    assert loaded.variant == "sensor_only"
