"""Eight-ray distance perception independent of the rendering layer."""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import Point, Segment, raycast

RAY_ANGLES: tuple[float, ...] = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)


@dataclass(frozen=True)
class SensorReading:
    distance: float
    hit: Point


class RaySensors:
    def __init__(self, maximum_distance: float = 400.0):
        self.maximum_distance = maximum_distance

    def read(self, origin: Point, heading: float, segments: list[Segment]) -> list[SensorReading]:
        return [
            SensorReading(*raycast(origin, heading + offset, self.maximum_distance, segments))
            for offset in RAY_ANGLES
        ]

