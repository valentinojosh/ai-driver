from __future__ import annotations

import json

import pytest

from ai_driver.environment import DrivingEnv
from ai_driver.geometry import point_segment_distance, polyline_segments
from ai_driver.runtime import CURATED_TRACKS, DEVELOPMENT_TRACKS, FINAL_BLIND_TRACKS, TRAIN_TRACKS, track_split
from ai_driver.track import Gate, TrackData, TrackProgress, load_track, validate_track


def linear_track() -> TrackData:
    return TrackData(
        identifier="linear",
        name="Linear",
        width=500,
        height=200,
        boundaries=[],
        start=(50, 100),
        start_heading=0,
        checkpoints=[Gate((100, 50), (100, 150))],
        finish=Gate((200, 50), (200, 150)),
    )


def test_progress_requires_ordered_gates() -> None:
    progress = TrackProgress(linear_track())
    progress.update((50, 100), (210, 100))
    assert progress.next_gate_index == 1
    assert progress.next_gate == linear_track().finish


def test_progress_completes_after_checkpoint_then_finish() -> None:
    progress = TrackProgress(linear_track())
    first = progress.update((50, 100), (110, 100))
    second = progress.update((110, 100), (210, 100))
    assert first.checkpoint_crossed
    assert second.completed
    assert progress.fraction((210, 100)) == 1.0


def test_reverse_crossing_is_rejected() -> None:
    progress = TrackProgress(linear_track())
    update = progress.update((110, 100), (90, 100))
    assert update.reverse_crossing
    assert progress.next_gate_index == 0


def test_legacy_track_json_remains_loadable(tmp_path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps({"segments": [[[0, 0], [10, 0]]], "start_point": [2, 2], "end_point": [8, 2]}),
        encoding="utf-8",
    )
    track = load_track(path)
    assert track.start == (2.0, 2.0)
    assert track.boundary_segments == [((0.0, 0.0), (10.0, 0.0))]
    assert track.finish.center == pytest.approx((8, 2))


def test_all_curated_gates_span_opposing_boundaries() -> None:
    for path in CURATED_TRACKS:
        validate_track(load_track(path), require_gate_boundary_coverage=True)


@pytest.mark.parametrize("paths, expected_split", ((DEVELOPMENT_TRACKS, "development"), (FINAL_BLIND_TRACKS, "final_blind")))
def test_road_courses_parse_reset_and_have_twelve_checkpoints(paths, expected_split) -> None:
    road_course = next(path for path in paths if path.stem.endswith("road_course"))
    track = load_track(road_course)
    assert len(track.checkpoints) == 12
    assert track_split(road_course) == expected_split
    observation, info = DrivingEnv(track).reset(seed=17)
    assert observation.shape == (11,)
    assert info["checkpoint_count"] == 13


def _gate_boundary_indexes(track, gate) -> set[int]:
    indexes = set()
    for endpoint in (gate.start, gate.end):
        distances = [
            min(point_segment_distance(endpoint, *segment) for segment in polyline_segments([boundary]))
            for boundary in track.boundaries
        ]
        indexes.add(min(range(len(distances)), key=distances.__getitem__))
    return indexes


@pytest.mark.parametrize("path", (*DEVELOPMENT_TRACKS, *FINAL_BLIND_TRACKS))
def test_new_road_course_checkpoints_span_full_corridor(path) -> None:
    track = load_track(path)
    for checkpoint in track.checkpoints:
        assert _gate_boundary_indexes(track, checkpoint) == {0, 1}


@pytest.mark.parametrize("path", (*DEVELOPMENT_TRACKS, *FINAL_BLIND_TRACKS))
def test_new_road_course_finish_spans_full_corridor(path) -> None:
    track = load_track(path)
    assert _gate_boundary_indexes(track, track.finish) == {0, 1}


def test_validation_rejects_self_intersecting_boundary() -> None:
    track = linear_track()
    track.boundaries = [[(0, 0), (100, 100), (0, 100), (100, 0)]]
    with pytest.raises(ValueError, match="self-intersects"):
        validate_track(track)


def test_chicane_second_gate_catches_previous_gap() -> None:
    chicane = load_track(next(path for path in TRAIN_TRACKS if path.stem == "chicane"))
    progress = TrackProgress(chicane)
    progress.update((440, 525), (460, 525))
    assert progress.next_gate_index == 1
    update = progress.update((740, 450), (760, 450))
    assert update.checkpoint_crossed
    assert progress.next_gate_index == 2


def test_validation_rejects_gate_endpoint_gap() -> None:
    track = linear_track()
    track.boundaries = [[(0, 50), (500, 50)], [(0, 150), (500, 150)]]
    track.checkpoints = [Gate((100, 75), (100, 150))]
    with pytest.raises(ValueError, match="does not meet a boundary"):
        validate_track(track, require_gate_boundary_coverage=True)
