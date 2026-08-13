from __future__ import annotations

import pytest

from ai_driver.geometry import point_segment_distance, raycast, segment_intersection
from ai_driver.sensors import RAY_ANGLES, RaySensors


def test_segments_intersect_at_expected_point() -> None:
    hit = segment_intersection((0, 0), (10, 10), (0, 10), (10, 0))
    assert hit == pytest.approx((5, 5))


def test_parallel_segments_do_not_intersect() -> None:
    assert segment_intersection((0, 0), (10, 0), (0, 2), (10, 2)) is None


def test_collinear_segments_return_first_overlap() -> None:
    assert segment_intersection((0, 0), (10, 0), (5, 0), (15, 0)) == pytest.approx((5, 0))


def test_raycast_returns_nearest_boundary() -> None:
    distance, hit = raycast((0, 0), 0, 100, [((30, -10), (30, 10)), ((60, -10), (60, 10))])
    assert distance == pytest.approx(30)
    assert hit == pytest.approx((30, 0))


def test_eight_ray_sensor_identity_is_preserved() -> None:
    readings = RaySensors(maximum_distance=100).read((0, 0), 0, [])
    assert len(RAY_ANGLES) == 8
    assert len(readings) == 8
    assert [reading.distance for reading in readings] == [100] * 8


def test_point_segment_distance_uses_finite_segment() -> None:
    assert point_segment_distance((5, 3), (0, 0), (10, 0)) == pytest.approx(3)
    assert point_segment_distance((12, 0), (0, 0), (10, 0)) == pytest.approx(2)
