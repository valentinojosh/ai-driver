# AI Driver

AI Driver is a reinforcement-learning project in which a Deep Q-Network learns to navigate a custom deterministic driving environment. The repository combines headless simulation, editable tracks, reproducible training, fixed-seed evaluation, and interactive Pyglet playback.

The central experiment is a controlled observation ablation: does limited track-relative context improve learning efficiency and driving performance when every other part of the DQN experiment remains fixed?

Smoke runs validate the pipeline, not driving performance; measured conclusions will be added only after the documented local comparative experiment.

## What is implemented

- Deterministic Gym-style `reset()` / `step()` simulation independent of rendering
- Shared manual and agent vehicle physics with movement substeps to prevent collision tunneling
- Eight normalized ray sensors, ordered checkpoints, continuous track progress, collision detection, and stall termination
- Integrated Pyglet manual driving and track editor with start-heading, finish, checkpoints, smoothing, undo, and save/load
- TensorFlow/Keras DQN with online and target networks, replay memory, epsilon-greedy exploration, and resumable latest checkpoints
- Periodic training-track validation that preserves the strongest greedy policy as a separate best checkpoint
- Controlled sensor-only and track-aware observation variants
- Three training tracks, two development-generalization tracks, and one explicitly gated blind final circuit
- Seeded random-policy baseline, nominal deterministic evaluation, and collision-checked robustness scenarios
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
    Train --> Latest["Latest resumable checkpoint"]
    DQN --> Validation["Training-track validation"]
    Validation --> Best["Best inference checkpoint"]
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
python validate_tracks.py
python devices.py --device auto
python compare.py --profile smoke --seeds 7 --evaluation-seeds 101 --robustness-seeds 401 --episodes-per-track 1 --device cpu --output results/smoke-validation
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
python train.py --variant track_aware --profile short --seed 7 --validation-every 25 --device auto --run-dir results/runs/track-aware-short-seed-7
```

Revised one-seed short comparison with training and development evaluation. This command does not touch the blind final circuit:

```powershell
python compare.py --profile short --seeds 7 --evaluation-seeds 101 202 303 --robustness-seeds 401 402 403 --episodes-per-track 3 --device auto --output results/revised-short-experiment
```

The final portfolio experiment runs both DQN variants across three seeds, completes all six training/model-selection runs, then evaluates the random baseline and explicitly unblinds the final circuit. Freeze the code and all track geometry before starting it:

```powershell
python compare.py --profile portfolio --seeds 7 17 27 --evaluation-seeds 101 202 303 --robustness-seeds 401 402 403 404 405 --episodes-per-track 3 --robustness-episodes-per-track 5 --include-final-test --device auto --output results/final-portfolio-experiment
```

The runner recognizes completed runs and resumes checkpoints for incomplete constituent runs.

## Resume and evaluate

Resume a specific interrupted run, extending its episode budget if required:

```powershell
python train.py --resume results/runs/track-aware-short-seed-7 --episodes 500 --device auto
```

Evaluate the selected best checkpoint on the development-generalization split:

```powershell
python evaluate.py --checkpoint results/runs/track-aware-short-seed-7/checkpoint/best --split development --seeds 101 202 303 --episodes-per-track 3 --device auto --output results/development-nominal
```

Evaluate deterministic policy adaptability from safe seeded start perturbations:

```powershell
python evaluate.py --checkpoint results/runs/track-aware-short-seed-7/checkpoint/best --split development --seeds 401 402 403 404 405 --episodes-per-track 5 --robustness --device auto --output results/development-robustness
```

Evaluate the random baseline:

```powershell
python evaluate.py --random --split development --seeds 101 202 303 --episodes-per-track 3 --output results/random-development
```

Regenerate an existing comparative report without training:

```powershell
python compare.py --output results/final-portfolio-experiment --report-only
```

## Drive, edit, and watch

Manual driving:

```powershell
python main.py --track tracks/train/oval.json
python main.py --track tracks/eval/development_road_course.json
python main.py --track tracks/final/final_road_course.json
```

Track editor:

```powershell
python -m ai_driver.editor --output tracks/custom/my-track.json
```

The legacy short experiment predates best/latest checkpoint separation. Its available checkpoints can be played on the development road course directly:

```powershell
python main.py --track tracks/eval/development_road_course.json --model results/short-experiment/runs/sensor_only-seed-7/checkpoint --variant sensor_only
python main.py --track tracks/eval/development_road_course.json --model results/short-experiment/runs/track_aware-seed-7/checkpoint --variant track_aware
python main.py --track tracks/eval/development_road_course.json --model results/short-experiment/runs/track_aware-seed-7/checkpoint --variant track_aware --robustness --scenario-seed 402
```

Use `A` to toggle AI/manual control, `D` to toggle rays, `R` to reset, arrow keys to drive, and Space to brake.

Nominal evaluation deliberately repeats the same trajectory: both the start and greedy policy are deterministic. Robustness mode varies only the safe starting pose while leaving the policy greedy, so different trajectories measure observation-driven adaptation rather than injected exploration noise.

The S-bend and development road course are excluded from training and model selection but may be inspected repeatedly during development. The final road course lives in a separate split. Ordinary smoke, short, playback, and evaluation commands cannot run a trained model on it implicitly: comparison requires `--include-final-test`, standalone evaluation requires `--split final_blind`, and playback requires `--include-final-test`. Manual human driving does not count as model evidence and remains available without an opt-in flag.

## Device behavior on Windows

CPU training is fully supported. Current TensorFlow releases do not provide normal CUDA GPU support on native Windows; TensorFlow 2.10 was the last release with that support. For an NVIDIA GPU with current TensorFlow, use WSL2 and follow the [official TensorFlow pip installation guide](https://www.tensorflow.org/install/pip). Run `python devices.py --device auto` inside that environment and confirm a GPU is visible and selected before assuming acceleration is active.

## Repository layout

```text
ai_driver/     simulation, DQN, training, evaluation, reporting, UI, and editor
tracks/train/  three curated training tracks
tracks/eval/   S-bend and development road course used for development generalization
tracks/final/  blind final road course, explicitly gated from learned-policy evaluation
tests/         deterministic environment, DQN, pipeline, and playback tests
train.py       individual headless training and resume CLI
evaluate.py    deterministic DQN or random-policy evaluation CLI
compare.py     multi-seed controlled experiment and reporting
benchmark.py   measured local throughput and runtime projection
devices.py     TensorFlow device report
validate_tracks.py  curated gate/boundary validation
```

Generated checkpoints, raw metrics, results, and plots are ignored by Git. Selected validated results can be promoted into public documentation after the final local experiment.

## License

This project is available under the [MIT License](LICENSE).
