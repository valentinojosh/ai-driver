"""Measure local headless environment and DQN update throughput."""

from __future__ import annotations

import argparse
import time

from ai_driver.dqn import DQNAgent, DQNConfig
from ai_driver.environment import DrivingEnv
from ai_driver.runtime import TRAIN_TRACKS, print_device_report, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("sensor_only", "track_aware"), default="track_aware")
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--project-steps", type=int, default=1_000_000)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    device, report = select_device(args.device)
    print_device_report(report)
    config = DQNConfig(
        variant=args.variant,
        replay_capacity=max(args.steps, 1_000),
        minimum_replay_size=64,
        batch_size=64,
        seed=7,
    )
    agent = DQNAgent(config, device=device)
    env = DrivingEnv(TRAIN_TRACKS[0], max_steps=500)
    observation, _ = env.reset(seed=7)
    updates = 0
    started = time.perf_counter()
    for index in range(args.steps):
        action = agent.act(observation)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        agent.remember(observation, action, reward, next_observation, terminated or truncated)
        if agent.train_step() is not None:
            updates += 1
        observation = next_observation
        if terminated or truncated:
            observation, _ = env.reset(seed=7 + index)
    elapsed = time.perf_counter() - started
    steps_per_second = args.steps / elapsed
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Environment steps/second (including DQN work): {steps_per_second:.1f}")
    print(f"Training updates/second: {updates / elapsed:.1f}")
    print(f"Projected {args.project_steps:,}-step runtime: {args.project_steps / steps_per_second / 60:.1f} minutes")


if __name__ == "__main__":
    main()
