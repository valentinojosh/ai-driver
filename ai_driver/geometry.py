"""Deterministic two-dimensional geometry used by simulation and rendering."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

Point = tuple[float, float]
Segment = tuple[Point, Point]


def _cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _subtract(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(point: Point, start: Point, end: Point) -> float:
    """Return the shortest distance from a point to a finite segment."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-12:
        return distance(point, start)
    projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    projection = max(0.0, min(1.0, projection))
    nearest = start[0] + projection * dx, start[1] + projection * dy
    return distance(point, nearest)


def segment_intersection(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
    epsilon: float = 1e-9,
) -> Point | None:
    """Return the first shared point of two finite segments, if one exists."""
    direction_a = _subtract(first_end, first_start)
    direction_b = _subtract(second_end, second_start)
    offset = _subtract(second_start, first_start)
    denominator = _cross(direction_a, direction_b)

    if abs(denominator) <= epsilon:
        if abs(_cross(offset, direction_a)) > epsilon:
            return None
        length_squared = direction_a[0] ** 2 + direction_a[1] ** 2
        if length_squared <= epsilon:
            return first_start if distance(first_start, second_start) <= epsilon else None
        start_t = (offset[0] * direction_a[0] + offset[1] * direction_a[1]) / length_squared
        end_offset = _subtract(second_end, first_start)
        end_t = (end_offset[0] * direction_a[0] + end_offset[1] * direction_a[1]) / length_squared
        overlap_start = max(0.0, min(start_t, end_t))
        overlap_end = min(1.0, max(start_t, end_t))
        if overlap_start > overlap_end + epsilon:
            return None
        return (
            first_start[0] + direction_a[0] * overlap_start,
            first_start[1] + direction_a[1] * overlap_start,
        )

    first_t = _cross(offset, direction_b) / denominator
    second_t = _cross(offset, direction_a) / denominator
    if -epsilon <= first_t <= 1.0 + epsilon and -epsilon <= second_t <= 1.0 + epsilon:
        return (
            first_start[0] + first_t * direction_a[0],
            first_start[1] + first_t * direction_a[1],
        )
    return None


def polyline_segments(polylines: Iterable[Sequence[Sequence[float]]]) -> list[Segment]:
    segments: list[Segment] = []
    for polyline in polylines:
        points = [(float(point[0]), float(point[1])) for point in polyline]
        segments.extend(zip(points, points[1:]))
    return segments


def oriented_rectangle(center: Point, length: float, width: float, heading: float) -> list[Point]:
    """Return rectangle corners for a heading measured counter-clockwise from +x."""
    radians = math.radians(heading)
    forward = math.cos(radians), math.sin(radians)
    right = -forward[1], forward[0]
    half_length = length / 2.0
    half_width = width / 2.0
    return [
        (
            center[0] + forward[0] * half_length + right[0] * half_width,
            center[1] + forward[1] * half_length + right[1] * half_width,
        ),
        (
            center[0] - forward[0] * half_length + right[0] * half_width,
            center[1] - forward[1] * half_length + right[1] * half_width,
        ),
        (
            center[0] - forward[0] * half_length - right[0] * half_width,
            center[1] - forward[1] * half_length - right[1] * half_width,
        ),
        (
            center[0] + forward[0] * half_length - right[0] * half_width,
            center[1] + forward[1] * half_length - right[1] * half_width,
        ),
    ]


def polygon_edges(points: Sequence[Point]) -> list[Segment]:
    return list(zip(points, [*points[1:], points[0]]))


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return whether a point is inside a polygon."""
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if (current[1] > point[1]) != (previous[1] > point[1]):
            crossing_x = (
                (previous[0] - current[0])
                * (point[1] - current[1])
                / (previous[1] - current[1])
                + current[0]
            )
            if point[0] < crossing_x:
                inside = not inside
        previous = current
    return inside


def polygon_intersects_segments(polygon: Sequence[Point], segments: Iterable[Segment]) -> bool:
    edges = polygon_edges(polygon)
    for boundary in segments:
        if any(segment_intersection(*edge, *boundary) is not None for edge in edges):
            return True
        if point_in_polygon(boundary[0], polygon) or point_in_polygon(boundary[1], polygon):
            return True
    return False


def raycast(
    origin: Point,
    angle_degrees: float,
    max_distance: float,
    segments: Iterable[Segment],
) -> tuple[float, Point]:
    radians = math.radians(angle_degrees)
    ray_end = (
        origin[0] + math.cos(radians) * max_distance,
        origin[1] + math.sin(radians) * max_distance,
    )
    nearest_distance = max_distance
    nearest_point = ray_end
    for segment in segments:
        hit = segment_intersection(origin, ray_end, *segment)
        if hit is None:
            continue
        hit_distance = distance(origin, hit)
        if 1e-7 < hit_distance < nearest_distance:
            nearest_distance = hit_distance
            nearest_point = hit
    return nearest_distance, nearest_point


def signed_angle_difference(target: float, current: float) -> float:
    """Return the shortest signed angle from current heading to target heading."""
    return (target - current + 180.0) % 360.0 - 180.0
