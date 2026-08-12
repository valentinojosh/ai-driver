"""Report TensorFlow devices without starting a training run."""

from __future__ import annotations

import argparse

from ai_driver.runtime import print_device_report, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    _, report = select_device(args.device)
    print_device_report(report)


if __name__ == "__main__":
    main()
