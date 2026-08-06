"""Launch the interactive AI Driver application."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drive manually or replay a trained DQN policy")
    parser.add_argument("--track", type=Path, default=ROOT / "tracks" / "train" / "oval.json")
    parser.add_argument("--model", type=Path, help="Optional .keras model for AI playback")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    track = args.track if args.track.is_absolute() else ROOT / args.track
    model = None if args.model is None else (args.model if args.model.is_absolute() else ROOT / args.model)
    from ai_driver.app import run

    run(track, model)


if __name__ == "__main__":
    main()
