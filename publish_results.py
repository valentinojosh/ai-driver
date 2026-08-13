"""Regenerate compact public artifacts from an existing completed experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_driver.reporting import publish_results
from ai_driver.runtime import ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=ROOT / "results" / "final-portfolio-experiment",
    )
    parser.add_argument("--results", type=Path, default=ROOT / "docs" / "results")
    parser.add_argument("--images", type=Path, default=ROOT / "docs" / "images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = args.experiment if args.experiment.is_absolute() else ROOT / args.experiment
    results = args.results if args.results.is_absolute() else ROOT / args.results
    images = args.images if args.images.is_absolute() else ROOT / args.images
    publish_results(experiment, results, images)
    print(f"Public results: {results}")
    print(f"Publication charts: {images}")


if __name__ == "__main__":
    main()
