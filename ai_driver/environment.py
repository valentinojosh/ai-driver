"""Headless deterministic driving environment with a Gym-style API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import oriented_rectangle, polygon_intersects_segments, signed_angle_difference
from .sensors import RaySensors, SensorReading
from .track import TrackData, TrackProgress, load_track
from .vehicle import ACTION_CONTROLS, Control, VehicleConfig, VehicleModel, VehicleState


@dataclass(frozen=True)
class RewardConfig:
    progress_scale: float = 10.0
    checkpoint_bonus: float = 5.0
    completion_bonus: float = 50.0
    collision_penalty: float = -25.0
    reverse_gate_penalty: float = -5.0
    stalled_penalty: float = -5.0
    step_penalty: float = -0.01


class DrivingEnv:
    """A compact environment designed for deterministic DQN training."""

    observation_size = 11
    action_size = len(ACTION_CONTROLS)

    def __init__(
        self,
        track: TrackData | str | Path,
        *,
        dt: float = 1.0 / 30.0,
        max_steps: int = 1_500,
        stall_steps: int = 300,
        vehicle_config: VehicleConfig | None = None,
        reward_config: RewardConfig | None = None,
    ):
        self.track = load_track(track) if isinstance(track, (str, Path)) else track
        self.dt = dt
        self.max_steps = max_steps
        self.stall_steps = stall_steps
        self.vehicle = VehicleModel(vehicle_config)
        self.rewards = reward_config or RewardConfig()
        self.sensors = RaySensors()
        self._rng = np.random.default_rng()
        self.state = VehicleState(*self.track.start, self.track.start_heading)
        self.progress = TrackProgress(self.track)
        self.step_count = 0
        self.stalled_count = 0
        self.best_progress = 0.0
        self.terminated = False
        self.truncated = False
        self.last_sensor_readings: list[SensorReading] = []

    def reset(
        self,
        seed: int | None = None,
        *,
        initial_state: VehicleState | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._rng = np.random.default_rng(seed)
        candidate = initial_state or VehicleState(*self.track.start, self.track.start_heading, 0.0)
        if self.pose_collides(candidate):
            raise ValueError("Initial vehicle state collides with the track boundary or bounds")
        self.state = candidate
        self.progress = TrackProgress(self.track)
        self.step_count = 0
        self.stalled_count = 0
        self.best_progress = 0.0
        self.terminated = False
        self.truncated = False
        observation = self._observation()
        return observation, self._info(collision=False, completed=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.step_control(self.vehicle.action_control(int(action)))

    def step_control(self, control: Control) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.terminated or self.truncated:
            raise RuntimeError("Episode is finished; call reset() before stepping again")

        previous_position = self.state.position
        controlled_state = self.vehicle.apply_control(self.state, control, self.dt)
        travel_distance = abs(controlled_state.speed) * self.dt
        substeps = max(1, math.ceil(travel_distance / self.vehicle.config.maximum_substep_distance))
        substep_dt = self.dt / substeps
        collision = False
        candidate = controlled_state
        for _ in range(substeps):
            candidate = self.vehicle.move(candidate, substep_dt)
            if self._pose_collides(candidate):
                collision = True
                break
            self.state = candidate

        progress_update = self.progress.update(previous_position, self.state.position)
        reward = self.rewards.step_penalty + progress_update.delta * self.rewards.progress_scale
        if progress_update.checkpoint_crossed:
            reward += self.rewards.checkpoint_bonus
        if progress_update.reverse_crossing:
            reward += self.rewards.reverse_gate_penalty
        if collision:
            reward += self.rewards.collision_penalty
            self.terminated = True
        if progress_update.completed:
            reward += self.rewards.completion_bonus
            self.terminated = True

        self.step_count += 1
        current_progress = self.progress.fraction(self.state.position)
        if current_progress > self.best_progress + 1e-4:
            self.best_progress = current_progress
            self.stalled_count = 0
        else:
            self.stalled_count += 1
        if not self.terminated and self.stalled_count >= self.stall_steps:
            reward += self.rewards.stalled_penalty
            self.truncated = True
        if not self.terminated and self.step_count >= self.max_steps:
            self.truncated = True

        observation = self._observation()
        return observation, float(reward), self.terminated, self.truncated, self._info(
            collision=collision,
            completed=progress_update.completed,
            checkpoint_crossed=progress_update.checkpoint_crossed,
        )

    def _pose_collides(self, state: VehicleState) -> bool:
        corners = oriented_rectangle(
            state.position,
            self.vehicle.config.length,
            self.vehicle.config.width,
            state.heading,
        )
        if any(
            point[0] < 0.0
            or point[0] > self.track.width
            or point[1] < 0.0
            or point[1] > self.track.height
            for point in corners
        ):
            return True
        return polygon_intersects_segments(corners, self.track.boundary_segments)

    def pose_collides(self, state: VehicleState) -> bool:
        """Return whether a vehicle pose intersects track geometry or screen bounds."""
        return self._pose_collides(state)

    def _observation(self) -> np.ndarray:
        self.last_sensor_readings = self.sensors.read(
            self.state.position,
            self.state.heading,
            self.track.boundary_segments,
        )
        normalized_rays = [
            reading.distance / self.sensors.maximum_distance
            for reading in self.last_sensor_readings
        ]
        normalized_speed = self.state.speed / self.vehicle.config.maximum_speed
        next_gate = self.progress.next_gate
        if next_gate is None:
            heading_error = 0.0
            normalized_distance = 0.0
        else:
            dx = next_gate.center[0] - self.state.x
            dy = next_gate.center[1] - self.state.y
            target_heading = math.degrees(math.atan2(dy, dx))
            heading_error = signed_angle_difference(target_heading, self.state.heading) / 180.0
            normalized_distance = min(1.0, math.hypot(dx, dy) / self.track.diagonal)
        return np.asarray(
            [*normalized_rays, normalized_speed, heading_error, normalized_distance],
            dtype=np.float32,
        )

    def _info(
        self,
        *,
        collision: bool,
        completed: bool,
        checkpoint_crossed: bool = False,
    ) -> dict[str, Any]:
        return {
            "track_id": self.track.identifier,
            "step": self.step_count,
            "progress": self.progress.fraction(self.state.position),
            "checkpoint_index": self.progress.next_gate_index,
            "checkpoint_count": len(self.track.gates),
            "checkpoint_crossed": checkpoint_crossed,
            "collision": collision,
            "completed": completed,
            "speed": self.state.speed,
            "position": self.state.position,
            "heading": self.state.heading,
            "ray_distances": [reading.distance for reading in self.last_sensor_readings],
        }
