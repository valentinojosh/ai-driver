"""Shared deterministic vehicle physics for manual and agent control."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Control:
    throttle: float = 0.0
    steering: float = 0.0
    brake: bool = False


@dataclass(frozen=True)
class VehicleConfig:
    acceleration: float = 300.0
    reverse_acceleration: float = 220.0
    brake_deceleration: float = 500.0
    friction: float = 120.0
    maximum_speed: float = 420.0
    maximum_reverse_speed: float = 120.0
    turn_speed: float = 120.0
    length: float = 32.0
    width: float = 18.0
    maximum_substep_distance: float = 5.0


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    heading: float
    speed: float = 0.0

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y


ACTION_CONTROLS: tuple[Control, ...] = (
    Control(throttle=1.0, steering=1.0),
    Control(throttle=1.0),
    Control(throttle=1.0, steering=-1.0),
    Control(),
    Control(brake=True),
)


class VehicleModel:
    def __init__(self, config: VehicleConfig | None = None):
        self.config = config or VehicleConfig()

    def action_control(self, action: int) -> Control:
        if not 0 <= action < len(ACTION_CONTROLS):
            raise ValueError(f"Action must be in [0, {len(ACTION_CONTROLS) - 1}], got {action}")
        return ACTION_CONTROLS[action]

    def apply_control(self, state: VehicleState, control: Control, dt: float) -> VehicleState:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        throttle = max(-1.0, min(1.0, control.throttle))
        steering = max(-1.0, min(1.0, control.steering))
        speed = state.speed

        if control.brake:
            amount = self.config.brake_deceleration * dt
            speed = max(0.0, speed - amount) if speed >= 0.0 else min(0.0, speed + amount)
        elif throttle > 0.0:
            speed += self.config.acceleration * throttle * dt
        elif throttle < 0.0:
            speed += self.config.reverse_acceleration * throttle * dt
        else:
            amount = self.config.friction * dt
            speed = max(0.0, speed - amount) if speed >= 0.0 else min(0.0, speed + amount)

        speed = max(-self.config.maximum_reverse_speed, min(self.config.maximum_speed, speed))
        heading = state.heading
        if abs(speed) > 1e-6:
            speed_direction = -1.0 if speed < 0.0 else 1.0
            heading = (heading + steering * self.config.turn_speed * dt * speed_direction) % 360.0
        return VehicleState(state.x, state.y, heading, speed)

    @staticmethod
    def move(state: VehicleState, dt: float) -> VehicleState:
        radians = math.radians(state.heading)
        return VehicleState(
            state.x + math.cos(radians) * state.speed * dt,
            state.y + math.sin(radians) * state.speed * dt,
            state.heading,
            state.speed,
        )

