"""Validate all curated track files and gate-to-corridor coverage."""

from __future__ import annotations

from ai_driver.runtime import HELD_OUT_TRACKS, TRAIN_TRACKS
from ai_driver.track import load_track, validate_track


def main() -> None:
    paths = (*TRAIN_TRACKS, *HELD_OUT_TRACKS)
    for path in paths:
        track = load_track(path)
        validate_track(track, require_gate_boundary_coverage=True)
        print(f"valid: {path} ({len(track.gates)} ordered gates)")


if __name__ == "__main__":
    main()
