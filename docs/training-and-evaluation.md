# Training and evaluation methodology

## Experimental question

Does adding limited track-relative context improve DQN learning efficiency and final driving performance compared with ray sensors and speed alone under an equal training budget?

This is a state-representation ablation, not a comparison between unrelated algorithms.

## Policies

### Random baseline

A seeded uniform random policy chooses among the same five discrete actions as the learned agents. It does not train. Each evaluation episode receives a fixed seed and fresh policy random-number generator.

### Sensor-only DQN

`sensor_only` receives nine normalized values in this order:

1. forward ray distance;
2. forward-left ray distance;
3. forward-right ray distance;
4. left ray distance;
5. right ray distance;
6. rear-left ray distance;
7. rear-right ray distance;
8. rear ray distance; and
9. signed speed divided by maximum forward speed.

Ray distances are divided by the 400-pixel sensor maximum. Values are rendering-independent.

### Track-aware DQN

`track_aware` receives the same nine values plus:

10. the shortest signed heading error from the car heading to the center of the next ordered checkpoint/finish gate, divided by 180 degrees; and
11. Euclidean distance to that gate center divided by the track diagonal and clipped at one.

These two values supply local route context without exposing future gates or a complete map.

## Controlled variables

The two learned variants share:

- `DrivingEnv`, vehicle physics, five-action space, rewards, termination, and progress definition;
- training and evaluation track taxonomy;
- two 64-unit ReLU hidden layers and five linear Q outputs;
- Adam optimizer, learning rate, discount, replay capacity, warm-up, batch size, epsilon schedule, and target synchronization;
- episode and environment-step constraints;
- training and evaluation seed schedules; and
- evaluation methodology.

Only the input dimension and observation content differ.

## Tracks and split integrity

Training rotates deterministically through:

- `tracks/train/chicane.json`
- `tracks/train/oval.json`
- `tracks/train/rectangle.json`

Development evaluation contains:

- `tracks/eval/held_out_s_bend.json`, which was held out from training but has already been inspected during development; and
- `tracks/eval/development_road_course.json`, a roughly 3,350-pixel closed circuit with 12 intermediate gates, a long start straight, broad sweepers, a technical transition, and a tighter left-side complex.

These tracks may be used for debugging, preliminary playback, and robustness checks. They are never accepted for DQN training, periodic validation, early stopping, or best-checkpoint selection.

`tracks/final/final_road_course.json` is the blind final test. It is a distinct roughly 3,480-pixel circuit with 12 intermediate gates, an offset technical sequence on the right, long lower sweepers, and a different left-side return. It may be parsed, geometry-validated, rendered without a model, reset/stepped in deterministic environment tests, and driven manually. Learned-policy access is deliberately gated until the final portfolio command.

`python validate_tracks.py` verifies all six curated tracks. Gates must be non-zero, ordered at distinct positions, remain inside bounds, and connect opposing boundary polylines. Boundaries may not self-intersect. These checks prevent a legal corridor gap from bypassing a checkpoint and catch malformed road-course geometry without running a learned policy.

## DQN mechanics

The implementation uses an online Q-network, periodically synchronized target network, fixed-capacity replay ring buffer, uniform minibatch sampling, Huber loss, Adam, discounted bootstrap targets, and epsilon-greedy exploration. Inference calls always set `explore=False`.

Training keeps two checkpoint roles under each run:

- `checkpoint/latest/` is resumable. It contains online and target models, optimizer state, replay contents and sampling RNG, epsilon, agent RNG, counters, next episode, and current selection state.
- `checkpoint/best/` is for inference, evaluation, and playback. It contains the strongest validated online policy and transparent selection metadata, without duplicating replay memory.

Keras persists latest-checkpoint optimizer state. Training also writes `metadata.json`, `summary.json`, append-only `training_metrics.csv`, and `validation_metrics.csv`. `Ctrl+C` saves the last completed episode in `finally` and prints both checkpoint paths.

## Best-policy selection

Every 25 completed episodes by default—and at the final episode—the current greedy policy runs one fixed nominal-start validation episode on each of the three training tracks. Validation never explores, learns, samples replay, changes epsilon, or mutates counters.

Policies are ranked lexicographically by:

1. completion rate;
2. mean maximum track progress;
3. mean episode reward; and
4. lower mean successful-completion steps as a tie-breaker.

An improvement replaces `checkpoint/best`; `checkpoint/latest` continues to represent the most recent resumable training state. Optional `--early-stopping-patience N` stops after `N` validation intervals without improvement and is disabled by default. Development or blind-final nominal/robustness performance never participates in this decision. The validation entry point accepts only the three curated training paths and fails before training if another path is supplied.

## Nominal and robustness evaluation

Nominal evaluation uses the exact track start and a deterministic greedy DQN. Repeated runs therefore produce the same trajectory by design.

Robustness evaluation keeps the same deterministic policy but changes its initial observation through seeded conservative perturbations:

- longitudinal offset: at most 10 pixels;
- lateral offset: at most 20 pixels; and
- heading offset: at most 5 degrees.

Candidates are rejected deterministically if the vehicle rectangle intersects track geometry/bounds or if the position has advanced too far toward the first gate. The accepted scenario seed, coordinates, offsets, and heading are recorded. The same track/seed produces the same start for both DQN variants and the random baseline. Random-policy action RNG uses a separate recorded seed.

Robustness results use separate `training_robustness`, `development_robustness`, and—only after explicit opt-in—`final_blind_robustness` categories. They are never mixed into nominal aggregates.

## Metric definitions

### Training metrics

| Metric | Definition |
| --- | --- |
| `episode` | Zero-based episode index. |
| `environment_steps` | Cumulative calls to `DrivingEnv.step()` stored in replay. |
| `episode_reward` | Sum of all environment rewards in the episode. |
| `episode_steps` | Environment actions in the episode. |
| `max_progress` | Highest ordered-gate progress fraction reached during the episode. |
| `final_progress` | Ordered-gate progress fraction at termination. |
| `checkpoints_reached` | Highest next-gate index reached. The finish is included as the last gate. |
| `completed` | The final ordered finish gate was crossed in the valid direction. |
| `collision` | Vehicle geometry intersected a boundary or left screen bounds. |
| `stalled` | Progress failed to improve for the configured stall-step limit. |
| `termination_reason` | `completed`, `collision`, `stalled`, or `step_limit`. |
| `epsilon` | Exploration probability after the episode's training updates. |
| `mean_loss` | Arithmetic mean of finite minibatch Huber losses produced in the episode; blank before replay warm-up. |
| `training_updates` | Cumulative optimizer updates. |
| `elapsed_seconds` | Cumulative wall-clock training time, including prior resumed segments. |

Track progress is continuous within the current leg. If `N` ordered gates include checkpoints plus finish, progress is `(crossed gates + clipped approach fraction to the next gate) / N`. The approach fraction compares current distance to the distance at the start of that leg. Maximum progress is used for evaluation so post-progress collisions do not erase how far a policy drove.

### Evaluation metrics

| Metric | Definition |
| --- | --- |
| Completion rate | Completed episodes divided by evaluated episodes. |
| Mean / median track progress | Mean or median episode `max_progress`. |
| Worst-case track progress | Minimum episode `max_progress` in a robustness group. |
| Collision rate | Collision-terminated episodes divided by evaluated episodes. |
| Stall rate | Stall-truncated episodes divided by evaluated episodes. |
| Mean episode reward | Mean cumulative reward across episodes. |
| Mean episode length | Mean action count across episodes. |
| Mean successful completion steps | Mean step count only among completed episodes; `null` if none complete. |
| Simulated completion time | Successful steps multiplied by the fixed environment timestep (`1/30` second). This is simulated track time, not training wall-clock time. |

Results are reported separately as training performance, development generalization, blind final generalization when explicitly requested, and robustness. The blind-final report section is absent from ordinary development runs.

## Learning-efficiency measures

Reports calculate:

- episodes and cumulative environment steps to first successful completion;
- episodes, steps, and wall-clock time to the first episode reaching 75% maximum progress;
- rolling and final-20-episode mean reward and progress; and
- final deterministic evaluation after equal budgets.

The 75% threshold is defined before the final experiment. A missing threshold remains `null`; it is never substituted or inferred.

## Reproduction workflow

Run tests and a smoke experiment:

```powershell
python -m pytest -q
python validate_tracks.py
python compare.py --profile smoke --seeds 7 --evaluation-seeds 101 --robustness-seeds 401 --episodes-per-track 1 --device cpu --output results/smoke-validation
```

Measure this machine before selecting a budget:

```powershell
python devices.py --device auto
python benchmark.py --variant track_aware --steps 2000 --project-steps 1000000 --device auto
```

Rerun the revised short comparison before the portfolio budget:

```powershell
python compare.py --profile short --seeds 7 --evaluation-seeds 101 202 303 --robustness-seeds 401 402 403 --episodes-per-track 3 --device auto --output results/revised-short-experiment
```

Run the recommended three-seed final portfolio comparison. The runner completes all six training/model-selection runs before beginning evaluation. This is the first command that should expose trained agents to the blind final circuit:

```powershell
python compare.py --profile portfolio --seeds 7 17 27 --evaluation-seeds 101 202 303 --robustness-seeds 401 402 403 404 405 --episodes-per-track 3 --robustness-episodes-per-track 5 --include-final-test --device auto --output results/final-portfolio-experiment
```

The comparison runner resumes any constituent run containing an incomplete checkpoint. To extend or resume one run directly:

```powershell
python train.py --resume results/final-portfolio-experiment/runs/track_aware-seed-7 --episodes 2500 --device auto
```

Regenerate reports after evaluation data exists:

```powershell
python compare.py --output results/final-portfolio-experiment --report-only
```

Evaluate one selected model separately:

```powershell
python evaluate.py --checkpoint results/final-portfolio-experiment/runs/track_aware-seed-7/checkpoint/best --split development --seeds 101 202 303 --episodes-per-track 3 --device auto --output results/track-aware-development-nominal
python evaluate.py --checkpoint results/final-portfolio-experiment/runs/track_aware-seed-7/checkpoint/best --split development --seeds 401 402 403 404 405 --episodes-per-track 5 --robustness --device auto --output results/track-aware-development-robustness
```

Standalone final evaluation is intentionally explicit:

```powershell
python evaluate.py --checkpoint results/final-portfolio-experiment/runs/track_aware-seed-7/checkpoint/best --split final_blind --seeds 101 202 303 --episodes-per-track 3 --device auto --output results/track-aware-final-blind-nominal
```

Before starting the final command, freeze the code, training/evaluation settings, and all track geometry. Once it starts, treat the final circuit as unblinded: do not reshape or tune it in response to model performance, preserve the generated results, and report failures as well as successes.

Expected experiment outputs are `experiment_config.json`, per-run metadata/latest+best checkpoints/training+validation CSVs, nominal and robustness `evaluation_metrics.csv`, `summary.json`, `comparison.md`, and reward, progress, completion, and validation-performance charts under `charts/`.

## Results

**Pending final local experiment.**

Validated measurements and selected charts belong in this section after the full equal-budget, multi-seed experiment completes. Smoke-run rewards, progress, and completion rates must not be promoted as learned-policy results.
