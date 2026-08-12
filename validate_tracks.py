"""Validate all curated track files and gate-to-corridor coverage."""

from __future__ import annotations

from ai_driver.runtime import CURATED_TRACKS
from ai_driver.track import load_track, validate_track


def main() -> None:
    for path in CURATED_TRACKS:
        track = load_track(path)
        validate_track(track, require_gate_boundary_coverage=True)
        print(f"valid: {path} ({len(track.gates)} ordered gates)")


if __name__ == "__main__":
    main()
