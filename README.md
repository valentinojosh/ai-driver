# AI Driver

AI Driver is a reinforcement-learning project in which a Deep Q-Network learns to navigate a custom deterministic driving environment. The repository combines headless simulation, editable tracks, reproducible training, fixed-seed evaluation, and interactive Pyglet playback.

The central experiment is a controlled observation ablation: does limited track-relative context improve learning efficiency and driving performance when every other part of the DQN experiment remains fixed?

Smoke runs validate the pipeline, not driving performance; measured conclusions will be added only after the documented local comparative experiment.

## What is implemented

- Deterministic Gym-style `reset()` / `step()` simulation independent of rendering
- Shared manual and agent vehicle physics with movement substeps to prevent collision tunneling
- Eight normalized ray sensors, ordered checkpoints, continuous track progress, collision detection, and stall termination
- Integrated Pyglet manual driving and track editor with start-heading, finish, checkpoints, smoothing, undo, and save/load
- TensorFlow/Keras DQN with online and target networks, replay memory, epsilon-greedy exploration, and resumable checkpoints
- Controlled sensor-only and track-aware observation variants
- Three curated training tracks and one excluded held-out S-bend
- Seeded random-policy baseline and deterministic DQN evaluation
- CSV/JSON metrics, Markdown comparison reports, and selected charts
- Device reporting and measured-throughput projection

## Controlled DQN experiment

Both agents use five discrete actions, two 64-unit ReLU hidden layers, the same optimizer, replay policy, target synchronization, rewards, tracks, budgets, and seeds. Only the input representation changes:

| Variant | Values | Dimension |
| --- | --- | ---: |
| `sensor_only` | Eight normalized ray distances and normalized vehicle speed | 9 |
| `track_aware` | The sensor-only values plus signed heading error to the next ordered gate and distance to that gate normalized by track diagonal | 11 |

The third policy is a non-learning random baseline evaluated with the same track splits, episode constraints, and seed schedule. See [Training and evaluation](docs/training-and-evaluation.md) for the complete methodology and metric definitions.

## Architecture

```mermaid
flowchart LR
    Tracks["Versioned JSON tracks"] --> Env["Deterministic DrivingEnv"]
    Env --> State["9- or 11-value observation"]
    State --> DQN["Online DQN policy"]
    DQN --> Action["Five discrete controls"]
    Action --> Env
    Env --> Replay["Experience replay"]
    Replay --> Train["Minibatch updates"]
    Target["Target network"] --> Train
    Train --> DQN
    Env --> Pyglet["Manual / policy playback"]
    Metrics["CSV + JSON metrics"] --> Report["Comparison report + charts"]
```

`ai_driver/environment.py` owns simulation, rewards, termination, and observation generation. `ai_driver/dqn.py` owns the learning mechanics. Training and evaluation are headless; Pyglet is imported only for interactive driving, editing, and playback.

The [engineering retrospective](docs/engineering-retrospective.md) summarizes the simulation, observation, and reproducibility decisions behind this architecture.

## Setup

Python 3.10–3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

On Linux or WSL2, activate with `source .venv/bin/activate`.

## Verify and smoke test

```powershell
python -m pytest -q
python devices.py --device auto
python compare.py --profile smoke --seeds 7 --evaluation-seeds 101 --episodes-per-track 1 --device cpu --output results/smoke-validation
```

The smoke profile proves that experience reaches replay, weights update, target synchronization runs, checkpoints reload, evaluation executes, and reports generate. It is deliberately too small for performance conclusions.

## Measure local throughput

```powershell
python benchmark.py --variant track_aware --steps 2000 --project-steps 1000000 --device cpu
```

This reports measured environment steps/second, training updates/second, and a projection for the requested budget instead of promising a hardware-independent runtime.

## Train and compare

One development run:

```powershell
python train.py --variant track_aware --profile short --seed 7 --device auto --run-dir results/runs/track-aware-short-seed-7
```

The portfolio experiment runs both DQN variants across three seeds, evaluates the random baseline, evaluates training and held-out tracks, and generates the report:

```powershell
python compare.py --profile portfolio --seeds 7 17 27 --evaluation-seeds 101 202 303 --episodes-per-track 3 --device auto --output results/portfolio-experiment
```

The runner recognizes completed runs and resumes checkpoints for incomplete constituent runs.

## Resume and evaluate

Resume a specific interrupted run, extending its episode budget if required:

```powershell
python train.py --resume results/runs/track-aware-short-seed-7 --episodes 500 --device auto
```

Evaluate a checkpoint deterministically on the held-out track:

```powershell
python evaluate.py --checkpoint results/runs/track-aware-short-seed-7/checkpoint --split held_out --seeds 101 202 303 --episodes-per-track 3 --device auto --output results/held-out-evaluation
```

Evaluate the random baseline:

```powershell
python evaluate.py --random --split held_out --seeds 101 202 303 --episodes-per-track 3 --output results/random-held-out
```

Regenerate an existing comparative report without training:

```powershell
python compare.py --output results/portfolio-experiment --report-only
```

## Drive, edit, and watch

Manual driving:

```powershell
python main.py --track tracks/train/oval.json
```

Track editor:

```powershell
python -m ai_driver.editor --output tracks/custom/my-track.json
```

Deterministic trained-agent playback with ray visualization and telemetry:

```powershell
python main.py --track tracks/eval/held_out_s_bend.json --model results/portfolio-experiment/runs/sensor_only-seed-7/checkpoint --variant sensor_only
python main.py --track tracks/eval/held_out_s_bend.json --model results/portfolio-experiment/runs/track_aware-seed-7/checkpoint --variant track_aware
```

Use `A` to toggle AI/manual control, `D` to toggle rays, `R` to reset, arrow keys to drive, and Space to brake.

## Device behavior on Windows

CPU training is fully supported. Current TensorFlow releases do not provide normal CUDA GPU support on native Windows; TensorFlow 2.10 was the last release with that support. For an NVIDIA GPU with current TensorFlow, use WSL2 and follow the [official TensorFlow pip installation guide](https://www.tensorflow.org/install/pip). Run `python devices.py --device auto` inside that environment and confirm a GPU is visible and selected before assuming acceleration is active.

## Repository layout

```text
ai_driver/     simulation, DQN, training, evaluation, reporting, UI, and editor
tracks/train/  three curated training tracks
tracks/eval/   held-out S-bend used only for evaluation
tests/         deterministic environment, DQN, pipeline, and playback tests
train.py       individual headless training and resume CLI
evaluate.py    deterministic DQN or random-policy evaluation CLI
compare.py     multi-seed controlled experiment and reporting
benchmark.py   measured local throughput and runtime projection
devices.py     TensorFlow device report
```

Generated checkpoints, raw metrics, results, and plots are ignored by Git. Selected validated results can be promoted into public documentation after the final local experiment.

## License

This project is available under the [MIT License](LICENSE).
