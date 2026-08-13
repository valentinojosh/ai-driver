"""Reproducible, collision-free initial conditions for robustness evaluation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .environment import DrivingEnv
from .vehicle import VehicleState


@dataclass(frozen=True)
class StartScenario:
    seed: int
    initial_x: float
    initial_y: float
    longitudinal_offset: float
    lateral_offset: float
    position_offset: float
    initial_heading: float
    heading_offset: float

    @property
    def state(self) -> VehicleState:
        return VehicleState(self.initial_x, self.initial_y, self.initial_heading, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def nominal_scenario(env: DrivingEnv, seed: int) -> StartScenario:
    return StartScenario(
        seed=seed,
        initial_x=env.track.start[0],
        initial_y=env.track.start[1],
        longitudinal_offset=0.0,
        lateral_offset=0.0,
        position_offset=0.0,
        initial_heading=env.track.start_heading,
        heading_offset=0.0,
    )


def robustness_scenario(
    env: DrivingEnv,
    seed: int,
    *,
    maximum_longitudinal_offset: float = 10.0,
    maximum_lateral_offset: float = 20.0,
    maximum_heading_offset: float = 5.0,
    maximum_attempts: int = 100,
) -> StartScenario:
    """Generate a conservative seeded perturbation and reject unsafe candidates."""
    rng = np.random.default_rng(seed)
    radians = math.radians(env.track.start_heading)
    forward = math.cos(radians), math.sin(radians)
    lateral = -forward[1], forward[0]
    first_gate = env.track.gates[0]
    gate_vector = first_gate.center[0] - env.track.start[0], first_gate.center[1] - env.track.start[1]
    gate_distance_squared = gate_vector[0] ** 2 + gate_vector[1] ** 2
    for _ in range(maximum_attempts):
        longitudinal = float(rng.uniform(-maximum_longitudinal_offset, maximum_longitudinal_offset))
        sideways = float(rng.uniform(-maximum_lateral_offset, maximum_lateral_offset))
        heading_offset = float(rng.uniform(-maximum_heading_offset, maximum_heading_offset))
        x = env.track.start[0] + forward[0] * longitudinal + lateral[0] * sideways
        y = env.track.start[1] + forward[1] * longitudinal + lateral[1] * sideways
        state = VehicleState(x, y, (env.track.start_heading + heading_offset) % 360.0, 0.0)
        projection = (
            ((x - env.track.start[0]) * gate_vector[0] + (y - env.track.start[1]) * gate_vector[1])
            / gate_distance_squared
            if gate_distance_squared > 1e-9
            else 1.0
        )
        if projection >= 0.5 or env.pose_collides(state):
            continue
        return StartScenario(
            seed=seed,
            initial_x=x,
            initial_y=y,
            longitudinal_offset=longitudinal,
            lateral_offset=sideways,
            position_offset=math.hypot(longitudinal, sideways),
            initial_heading=state.heading,
            heading_offset=heading_offset,
        )
    raise RuntimeError(f"Unable to generate a safe robustness start for {env.track.identifier} seed {seed}")
