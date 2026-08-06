from __future__ import annotations

import json

import pytest

from ai_driver.track import Gate, TrackData, TrackProgress, load_track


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

