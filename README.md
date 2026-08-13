# AI Driver

AI Driver is a custom reinforcement-learning driving environment built to compare Deep Q-Network state representations under reproducible training, validation, robustness, and unseen-track evaluation. It combines a deterministic simulator, editable track geometry, interactive playback, resumable DQN training, and a completed six-run controlled experiment.

![A selected sensor-only DQN driving the training chicane with live ray sensors and telemetry](docs/images/hero-trained-policy.png)

*Authentic deterministic playback from `sensor_only-seed-27/checkpoint/best`; the selected policy completes this circuit.*

## What it does

- Runs vehicle physics, collision detection, progress tracking, rewards, and termination without a display
- Perceives track geometry through eight normalized ray sensors
- Supports manual driving, trained-policy playback, and a graphical track editor
- Trains TensorFlow/Keras DQNs with replay memory and a target network
- Preserves both the latest resumable state and the strongest validation-selected policy
- Compares sensor-only and track-aware observations under equal budgets across three seeds
- Evaluates nominal performance, bounded start-state robustness, development transfer, and a protected blind circuit
- Produces CSV/JSON evidence, Markdown reports, and publication-ready charts

## How it works

The environment exposes five discrete controls: throttle with either steering direction, straight throttle, coast, and brake. Movement is subdivided before collision checks so a fast vehicle cannot tunnel through a thin boundary. Ordered gates define valid progress and lap completion, while eight rays provide rendering-independent distance observations.

```mermaid
flowchart LR
    Track["Versioned JSON track"] --> Env["Deterministic DrivingEnv"]
    Env --> Rays["8 ray distances + speed"]
    Env --> Gate["Optional next-gate context"]
    Rays --> DQN["Online DQN"]
    Gate --> DQN
    DQN --> Action["5 discrete controls"]
    Action --> Env
    Env --> Replay["Replay buffer"]
    Replay --> Update["Huber-loss update"]
    Target["Target network"] --> Update
    Update --> DQN
    DQN --> Validation["Deterministic training-track validation"]
    Validation --> Best["Best inference checkpoint"]
    Update --> Latest["Latest resumable checkpoint"]
```

## Controlled experiment

The experiment isolates one variable: observation representation.

| Variant | Observation | Dimension |
| --- | --- | ---: |
| Sensor-only | Eight normalized ray distances + normalized signed speed | 9 |
| Track-aware | Sensor-only values + signed heading error and normalized distance to the next ordered gate | 11 |

Both variants used the same two 64-unit ReLU layers, optimizer, rewards, actions, replay strategy, target-network schedule, training tracks, seeds, and episode budgets. The completed experiment comprised:

- Three independent seeds per variant: `7`, `17`, and `27`
- 2,000 episodes per run; 12,000 logical training episodes total
- 2,062,856 environment steps and 2,050,862 network updates
- 5.43 aggregate recorded training hours across six runs
- A seeded random-policy baseline
- Deterministic nominal evaluation and bounded robustness perturbations
- Two development layouts and one explicitly gated blind final circuit

Training uses epsilon-greedy exploration. Formal evaluation disables exploration so measurements reflect the learned policy and remain reproducible.

## Results

Both DQN variants mastered the nominal training layouts and retained strong completion rates when the starting pose was perturbed by up to ±10 pixels longitudinally, ±20 pixels laterally, and ±5 degrees in heading.

| Evaluation | Sensor-only | Track-aware | Random |
| --- | ---: | ---: | ---: |
| Training nominal completion | **100.0%** | **100.0%** | 0.0% |
| Training robustness completion | **82.2%** | **84.4%** | 0.0% |
| Development nominal completion | **33.3%** | 0.0% | 0.0% |
| Development mean progress | **64.0%** | 26.5% | 17.0% |
| Blind-final mean progress | **15.3%** | 13.2% | 5.0% |

![Nominal and perturbed-start completion rates on the training tracks](docs/images/training-robustness-completion.png)

The simpler sensor-only representation also learned more efficiently in this experiment. Its first episode reaching at least 75% maximum ordered-gate progress occurred after approximately **6.9k environment steps on average**, compared with **13.6k** for track-aware, roughly half as many environment steps under this controlled setup.

![Environment steps to the first training episode reaching 75 percent maximum progress](docs/images/sample-efficiency.png)

Sensor-only transferred more effectively to the two development layouts. On the protected blind road course, neither DQN completed the full lap, but both progressed farther than the random baseline. That benchmark established the limit of zero-shot transfer from the current three-track training distribution without obscuring the strong training and robustness results.

Periodic model selection also mattered: every run’s strongest validated policy appeared before episode 2,000. Keeping `checkpoint/latest` for exact resume and `checkpoint/best` for evaluation prevented late-training drift from deciding the final comparison.

Detailed tables, definitions, and interpretation are in [Training and evaluation](docs/training-and-evaluation.md). Compact machine-readable evidence is available in [final-results.json](docs/results/final-results.json) and [evaluation-by-run.csv](docs/results/evaluation-by-run.csv).

## Engineering highlights

- Deterministic Gym-style `reset()` / `step()` simulation independent of Pyglet
- Shared manual and learned-policy vehicle physics
- Substep collision handling, oriented vehicle geometry, and ray/segment intersection
- Ordered checkpoints with continuous within-leg progress
- Curated-track validation for boundary self-intersection and full gate coverage
- Interactive track editor with start heading, finish, checkpoints, smoothing, undo, and save/load
- Seeded replay sampling, environment scenarios, training, and random baseline
- Latest checkpoints containing networks, optimizer, replay, counters, epsilon, and RNG state
- Lightweight best checkpoints chosen by deterministic training-track validation
- Explicit development/final splits and final-test leakage protection
- Strict normalization of equivalent resume-duplicate metrics for derived reporting
- Automated tests, reports, charts, and compact publication exports

## Development road course

![Model-free render of the development road course](docs/images/development-road-course.png)

The project includes three training layouts, an inspected S-bend, a substantial development road course, and a separate blind final road course. Development tracks can support debugging and qualitative playback but cannot enter training or best-checkpoint selection. The final split requires explicit CLI opt-in for learned-policy evaluation.

## Run locally

Python 3.10–3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python validate_tracks.py
```

Drive manually:

```powershell
python main.py --track tracks/eval/development_road_course.json
```

Create a track:

```powershell
python -m ai_driver.editor --output tracks/custom/my-track.json
```

Train a new short sensor-only run:

```powershell
python train.py --variant sensor_only --profile short --seed 7 --run-dir results/runs/sensor-only-seed-7
```

Play the best checkpoint produced by that run:

```powershell
python main.py --track tracks/train/chicane.json --model results/runs/sensor-only-seed-7/checkpoint/best --variant sensor_only
```

Evaluate a generated checkpoint on the development split:

```powershell
python evaluate.py --checkpoint results/runs/sensor-only-seed-7/checkpoint/best --split development --seeds 101 202 303 --episodes-per-track 3 --device auto --output results/development-evaluation
```

Regenerate reports and compact publication artifacts from a completed local experiment:

```powershell
python compare.py --output results/final-portfolio-experiment --report-only
python publish_results.py --experiment results/final-portfolio-experiment
```

The six final checkpoints and replay buffers are intentionally not committed; they remain local raw experiment artifacts. The repository publishes compact results and charts instead of large model binaries.

## Documentation

- [Training and evaluation methodology](docs/training-and-evaluation.md)
- [Engineering retrospective and AI Driver 2.0](docs/engineering-retrospective.md)
- [Compact final result JSON](docs/results/final-results.json)
- [Evaluation aggregates by source run](docs/results/evaluation-by-run.csv)

## Project status

The controlled multi-seed experiment and blind final evaluation are complete. This repository preserves the implementation, methodology, selected results, authentic media, and reproducible result-processing workflow.

## License

This project is available under the [MIT License](LICENSE).
