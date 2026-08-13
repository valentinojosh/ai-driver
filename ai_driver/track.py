"""Versioned track data, legacy loading, and ordered progress gates."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .geometry import Point, Segment, distance, point_segment_distance, polyline_segments, segment_intersection


@dataclass(frozen=True)
class Gate:
    start: Point
    end: Point

    @property
    def center(self) -> Point:
        return (self.start[0] + self.end[0]) / 2.0, (self.start[1] + self.end[1]) / 2.0

    @classmethod
    def from_value(cls, value: Any) -> "Gate":
        if isinstance(value, dict):
            return cls(tuple(map(float, value["start"])), tuple(map(float, value["end"])))
        return cls(tuple(map(float, value[0])), tuple(map(float, value[1])))

    def to_dict(self) -> dict[str, list[float]]:
        return {"start": list(self.start), "end": list(self.end)}


def _gate_around(point: Point, heading: float, length: float = 120.0) -> Gate:
    perpendicular = math.radians(heading + 90.0)
    offset = math.cos(perpendicular) * length / 2.0, math.sin(perpendicular) * length / 2.0
    return Gate(
        (point[0] - offset[0], point[1] - offset[1]),
        (point[0] + offset[0], point[1] + offset[1]),
    )


@dataclass
class TrackData:
    identifier: str
    name: str
    width: float
    height: float
    boundaries: list[list[Point]]
    start: Point
    start_heading: float
    finish: Gate
    checkpoints: list[Gate] = field(default_factory=list)

    @property
    def boundary_segments(self) -> list[Segment]:
        return polyline_segments(self.boundaries)

    @property
    def gates(self) -> list[Gate]:
        return [*self.checkpoints, self.finish]

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "custom") -> "TrackData":
        boundaries = data.get("boundaries", data.get("segments", []))
        start_value = data.get("start", data.get("start_point", [100.0, 100.0]))
        if isinstance(start_value, dict):
            start = tuple(map(float, start_value["position"]))
            start_heading = float(start_value.get("heading", data.get("start_heading", 0.0)))
        else:
            start = tuple(map(float, start_value))
            start_heading = float(data.get("start_heading", 90.0))

        finish_value = data.get("finish")
        if finish_value is not None:
            finish = Gate.from_value(finish_value)
        else:
            end = tuple(map(float, data.get("end_point", start)))
            finish = _gate_around(end, start_heading)

        return cls(
            identifier=str(data.get("id", source)),
            name=str(data.get("name", source.replace("_", " ").title())),
            width=float(data.get("width", 1600.0)),
            height=float(data.get("height", 900.0)),
            boundaries=[
                [tuple(map(float, point)) for point in polyline]
                for polyline in boundaries
            ],
            start=start,
            start_heading=start_heading,
            finish=finish,
            checkpoints=[Gate.from_value(value) for value in data.get("checkpoints", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "id": self.identifier,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "boundaries": [[list(point) for point in line] for line in self.boundaries],
            "start": {"position": list(self.start), "heading": self.start_heading},
            "finish": self.finish.to_dict(),
            "checkpoints": [gate.to_dict() for gate in self.checkpoints],
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_track(path: str | Path) -> TrackData:
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    return TrackData.from_dict(data, source.stem)


def validate_track(track: TrackData, *, require_gate_boundary_coverage: bool = False) -> None:
    """Validate structural invariants and optional curated-corridor gate coverage."""
    errors: list[str] = []
    if track.width <= 0.0 or track.height <= 0.0:
        errors.append("track dimensions must be positive")
    if not (0.0 <= track.start[0] <= track.width and 0.0 <= track.start[1] <= track.height):
        errors.append("start must be inside track bounds")
    for boundary_index, boundary in enumerate(track.boundaries, start=1):
        segments = polyline_segments([boundary])
        closed = len(boundary) > 2 and distance(boundary[0], boundary[-1]) <= 1e-6
        for first_index, first in enumerate(segments):
            for second_index in range(first_index + 2, len(segments)):
                if closed and first_index == 0 and second_index == len(segments) - 1:
                    continue
                second = segments[second_index]
                if segment_intersection(*first, *second) is not None:
                    errors.append(f"boundary {boundary_index} self-intersects")
                    break
            else:
                continue
            break
    previous_center = track.start
    for index, gate in enumerate(track.gates, start=1):
        label = "finish" if index == len(track.gates) else f"checkpoint {index}"
        if distance(gate.start, gate.end) <= 1e-6:
            errors.append(f"{label} must have non-zero length")
        if not all(0.0 <= point[0] <= track.width and 0.0 <= point[1] <= track.height for point in (gate.start, gate.end)):
            errors.append(f"{label} endpoints must be inside track bounds")
        if distance(previous_center, gate.center) <= 1.0:
            errors.append(f"{label} must be distinct from the preceding start/gate")
        previous_center = gate.center
        if require_gate_boundary_coverage:
            nearest_boundaries: list[int] = []
            for endpoint_name, endpoint in (("start", gate.start), ("end", gate.end)):
                distances = [
                    min(point_segment_distance(endpoint, first, second) for first, second in polyline_segments([boundary]))
                    for boundary in track.boundaries
                    if len(boundary) >= 2
                ]
                if not distances or min(distances) > 1.0:
                    errors.append(f"{label} {endpoint_name} does not meet a boundary")
                else:
                    nearest_boundaries.append(min(range(len(distances)), key=distances.__getitem__))
            if len(nearest_boundaries) == 2 and nearest_boundaries[0] == nearest_boundaries[1]:
                errors.append(f"{label} endpoints do not span opposing corridor boundaries")
    if errors:
        raise ValueError(f"Invalid track {track.identifier}: " + "; ".join(errors))


@dataclass
class ProgressUpdate:
    fraction_before: float
    fraction_after: float
    checkpoint_crossed: bool = False
    completed: bool = False
    reverse_crossing: bool = False

    @property
    def delta(self) -> float:
        return self.fraction_after - self.fraction_before


class TrackProgress:
    """Track ordered gates and continuous distance-based progress between them."""

    def __init__(self, track: TrackData):
        if not track.gates:
            raise ValueError("A track requires a finish gate")
        self.track = track
        self.next_gate_index = 0
        self.leg_start = track.start
        self.leg_start_distance = max(distance(self.leg_start, self.next_gate.center), 1.0)

    @property
    def next_gate(self) -> Gate | None:
        if self.next_gate_index >= len(self.track.gates):
            return None
        return self.track.gates[self.next_gate_index]

    def fraction(self, position: Point) -> float:
        gate_count = len(self.track.gates)
        if self.next_gate is None:
            return 1.0
        remaining = distance(position, self.next_gate.center)
        leg_fraction = max(0.0, min(1.0, 1.0 - remaining / self.leg_start_distance))
        return (self.next_gate_index + leg_fraction) / gate_count

    def update(self, previous: Point, current: Point) -> ProgressUpdate:
        before = self.fraction(previous)
        gate = self.next_gate
        checkpoint_crossed = False
        completed = False
        reverse_crossing = False
        if gate is not None and segment_intersection(previous, current, gate.start, gate.end) is not None:
            expected = gate.center[0] - self.leg_start[0], gate.center[1] - self.leg_start[1]
            movement = current[0] - previous[0], current[1] - previous[1]
            moving_forward = expected[0] * movement[0] + expected[1] * movement[1] > 0.0
            if moving_forward:
                checkpoint_crossed = True
                self.next_gate_index += 1
                completed = self.next_gate_index == len(self.track.gates)
                if not completed:
                    self.leg_start = gate.center
                    self.leg_start_distance = max(distance(self.leg_start, self.next_gate.center), 1.0)
            else:
                reverse_crossing = True
        after = self.fraction(current)
        return ProgressUpdate(before, after, checkpoint_crossed, completed, reverse_crossing)
