"""Readable TensorFlow DQN components for AI Driver experiments."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tensorflow as tf

ObservationVariant = Literal["sensor_only", "track_aware"]
OBSERVATION_SIZES: dict[ObservationVariant, int] = {
    "sensor_only": 9,
    "track_aware": 11,
}


def project_observation(observation: np.ndarray, variant: ObservationVariant) -> np.ndarray:
    """Return the controlled state representation used by a DQN variant."""
    value = np.asarray(observation, dtype=np.float32)
    if value.shape != (OBSERVATION_SIZES["track_aware"],):
        raise ValueError(f"Expected the environment's 11-value observation, got {value.shape}")
    if variant not in OBSERVATION_SIZES:
        raise ValueError(f"Unknown observation variant: {variant}")
    return value[: OBSERVATION_SIZES[variant]].copy()


@dataclass(frozen=True)
class DQNConfig:
    variant: ObservationVariant = "track_aware"
    action_size: int = 5
    hidden_layers: tuple[int, ...] = (64, 64)
    learning_rate: float = 0.001
    gamma: float = 0.99
    replay_capacity: int = 50_000
    minimum_replay_size: int = 1_000
    batch_size: int = 64
    epsilon_start: float = 1.0
    epsilon_minimum: float = 0.05
    epsilon_decay: float = 0.9995
    target_sync_interval: int = 500
    seed: int = 7

    @property
    def observation_size(self) -> int:
        return OBSERVATION_SIZES[self.variant]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DQNConfig":
        data = dict(value)
        data["hidden_layers"] = tuple(data.get("hidden_layers", (64, 64)))
        return cls(**data)


class ReplayBuffer:
    """Fixed-capacity ring buffer with reproducible sampling and persistence."""

    def __init__(self, capacity: int, observation_size: int, seed: int = 7):
        if capacity <= 0 or observation_size <= 0:
            raise ValueError("Replay capacity and observation size must be positive")
        self.capacity = int(capacity)
        self.observation_size = int(observation_size)
        self.states = np.zeros((capacity, observation_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, observation_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        if batch_size <= 0 or batch_size > self.size:
            raise ValueError(f"Cannot sample {batch_size} transitions from {self.size}")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            capacity=self.capacity,
            observation_size=self.observation_size,
            position=self.position,
            size=self.size,
            states=self.states[: self.size],
            actions=self.actions[: self.size],
            rewards=self.rewards[: self.size],
            next_states=self.next_states[: self.size],
            dones=self.dones[: self.size],
            rng_state=np.asarray(json.dumps(self.rng.bit_generator.state)),
        )

    @classmethod
    def load(cls, path: str | Path, seed: int = 7) -> "ReplayBuffer":
        with np.load(path, allow_pickle=False) as data:
            buffer = cls(int(data["capacity"]), int(data["observation_size"]), seed)
            buffer.size = int(data["size"])
            buffer.position = int(data["position"])
            buffer.states[: buffer.size] = data["states"]
            buffer.actions[: buffer.size] = data["actions"]
            buffer.rewards[: buffer.size] = data["rewards"]
            buffer.next_states[: buffer.size] = data["next_states"]
            buffer.dones[: buffer.size] = data["dones"]
            buffer.rng.bit_generator.state = json.loads(str(data["rng_state"]))
        return buffer


def _build_network(config: DQNConfig) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(config.observation_size,), name="observation")
    values = inputs
    for index, units in enumerate(config.hidden_layers, start=1):
        values = tf.keras.layers.Dense(units, activation="relu", name=f"hidden_{index}")(values)
    outputs = tf.keras.layers.Dense(config.action_size, name="q_values")(values)
    return tf.keras.Model(inputs, outputs, name=f"dqn_{config.variant}")


class DQNAgent:
    """Online/target-network DQN with epsilon-greedy exploration."""

    def __init__(
        self,
        config: DQNConfig | None = None,
        *,
        device: str = "/CPU:0",
        epsilon: float | None = None,
    ):
        self.config = config or DQNConfig()
        self.device = device
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        tf.keras.utils.set_random_seed(self.config.seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError):
            pass
        self.rng = np.random.default_rng(self.config.seed)
        with tf.device(self.device):
            self.online_network = _build_network(self.config)
            self.target_network = _build_network(self.config)
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
            self.loss_function = tf.keras.losses.Huber()
            self.online_network.compile(optimizer=self.optimizer, loss=self.loss_function)
        self.replay = ReplayBuffer(
            self.config.replay_capacity,
            self.config.observation_size,
            self.config.seed,
        )
        self.epsilon = self.config.epsilon_start if epsilon is None else float(epsilon)
        self.environment_steps = 0
        self.training_updates = 0
        self.sync_target_network()

    @property
    def variant(self) -> ObservationVariant:
        return self.config.variant

    def prepare_observation(self, observation: np.ndarray) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape == (self.config.observation_size,):
            return value.copy()
        return project_observation(value, self.variant)

    def act(self, observation: np.ndarray, *, explore: bool = True) -> int:
        state = self.prepare_observation(observation)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.config.action_size))
        with tf.device(self.device):
            q_values = self.online_network(state[np.newaxis, :], training=False)
        return int(tf.argmax(q_values[0]).numpy())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.add(
            self.prepare_observation(state),
            action,
            reward,
            self.prepare_observation(next_state),
            done,
        )
        self.environment_steps += 1

    def train_step(self) -> float | None:
        if len(self.replay) < max(self.config.minimum_replay_size, self.config.batch_size):
            return None
        states, actions, rewards, next_states, dones = self.replay.sample(self.config.batch_size)
        with tf.device(self.device):
            next_q_values = self.target_network(next_states, training=False)
            targets = rewards + self.config.gamma * tf.reduce_max(next_q_values, axis=1) * (1.0 - dones)
            with tf.GradientTape() as tape:
                q_values = self.online_network(states, training=True)
                action_mask = tf.one_hot(actions, self.config.action_size)
                selected_q_values = tf.reduce_sum(q_values * action_mask, axis=1)
                loss = self.loss_function(targets, selected_q_values)
            gradients = tape.gradient(loss, self.online_network.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, self.online_network.trainable_variables))
        self.training_updates += 1
        self.epsilon = max(self.config.epsilon_minimum, self.epsilon * self.config.epsilon_decay)
        if self.training_updates % self.config.target_sync_interval == 0:
            self.sync_target_network()
        return float(loss.numpy())

    def sync_target_network(self) -> None:
        self.target_network.set_weights(self.online_network.get_weights())

    def save(self, directory: str | Path, *, training_state: dict[str, Any] | None = None) -> Path:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        self.online_network.save(destination / "online.keras")
        self.target_network.save(destination / "target.keras")
        self.replay.save(destination / "replay.npz")
        state = {
            "config": asdict(self.config),
            "epsilon": self.epsilon,
            "environment_steps": self.environment_steps,
            "training_updates": self.training_updates,
            "device": self.device,
            "rng_state": self.rng.bit_generator.state,
            "training_state": training_state or {},
        }
        (destination / "agent_state.json").write_text(
            json.dumps(state, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    def save_policy(self, directory: str | Path, *, policy_state: dict[str, Any]) -> Path:
        """Persist an inference checkpoint without replay or resumable optimizer state."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        self.online_network.save(destination / "online.keras")
        state = {
            "config": asdict(self.config),
            "epsilon": 0.0,
            "environment_steps": self.environment_steps,
            "training_updates": self.training_updates,
            "device": self.device,
            "policy_state": policy_state,
        }
        (destination / "agent_state.json").write_text(
            json.dumps(state, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        device: str = "/CPU:0",
        epsilon: float | None = None,
        resume_training: bool = True,
    ) -> "DQNAgent":
        source = Path(directory)
        state = json.loads((source / "agent_state.json").read_text(encoding="utf-8"))
        config = DQNConfig.from_dict(state["config"])
        agent = cls(config, device=device, epsilon=state["epsilon"] if epsilon is None else epsilon)
        with tf.device(device):
            agent.online_network = tf.keras.models.load_model(
                source / "online.keras", compile=resume_training
            )
            target_path = source / "target.keras"
            if target_path.exists():
                agent.target_network = tf.keras.models.load_model(target_path, compile=False)
            else:
                agent.target_network.set_weights(agent.online_network.get_weights())
        if resume_training and agent.online_network.optimizer is not None:
            agent.optimizer = agent.online_network.optimizer
        replay_path = source / "replay.npz"
        if resume_training and replay_path.exists():
            agent.replay = ReplayBuffer.load(replay_path, config.seed)
        agent.environment_steps = int(state.get("environment_steps", 0))
        agent.training_updates = int(state.get("training_updates", 0))
        if "rng_state" in state:
            agent.rng.bit_generator.state = state["rng_state"]
        return agent

    @staticmethod
    def training_state(directory: str | Path) -> dict[str, Any]:
        state = json.loads((Path(directory) / "agent_state.json").read_text(encoding="utf-8"))
        return dict(state.get("training_state", {}))

    @staticmethod
    def policy_state(directory: str | Path) -> dict[str, Any]:
        state = json.loads((Path(directory) / "agent_state.json").read_text(encoding="utf-8"))
        return dict(state.get("policy_state", {}))
