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
- training and held-out track sets;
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

`tracks/eval/held_out_s_bend.json` is never selected by the default training configuration. It is reserved for transfer evaluation. Custom editor tracks demonstrate environment extensibility; trained policies are not claimed to generalize to every custom geometry.

## DQN mechanics

The implementation uses an online Q-network, periodically synchronized target network, fixed-capacity replay ring buffer, uniform minibatch sampling, Huber loss, Adam, discounted bootstrap targets, and epsilon-greedy exploration. Inference calls always set `explore=False`.

Each checkpoint directory contains:

- `online.keras` and `target.keras`;
- `replay.npz`, including replay contents and sampling RNG state; and
- `agent_state.json`, including configuration, epsilon, counters, agent RNG state, and next episode.

Keras persists online-network optimizer state. Training also writes `metadata.json`, `summary.json`, and append-only `training_metrics.csv`. `Ctrl+C` saves the last completed episode in `finally` and prints the checkpoint path.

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
| Collision rate | Collision-terminated episodes divided by evaluated episodes. |
| Stall rate | Stall-truncated episodes divided by evaluated episodes. |
| Mean episode reward | Mean cumulative reward across episodes. |
| Mean episode length | Mean action count across episodes. |
| Mean successful completion steps | Mean step count only among completed episodes; `null` if none complete. |

Results are reported separately for represented training tracks and the held-out S-bend, plus an overall aggregate.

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
python compare.py --profile smoke --seeds 7 --evaluation-seeds 101 --episodes-per-track 1 --device cpu --output results/smoke-validation
```

Measure this machine before selecting a budget:

```powershell
python devices.py --device auto
python benchmark.py --variant track_aware --steps 2000 --project-steps 1000000 --device auto
```

Run the recommended three-seed portfolio comparison:

```powershell
python compare.py --profile portfolio --seeds 7 17 27 --evaluation-seeds 101 202 303 --episodes-per-track 3 --device auto --output results/portfolio-experiment
```

The comparison runner resumes any constituent run containing an incomplete checkpoint. To extend or resume one run directly:

```powershell
python train.py --resume results/portfolio-experiment/runs/track_aware-seed-7 --episodes 2500 --device auto
```

Regenerate reports after evaluation data exists:

```powershell
python compare.py --output results/portfolio-experiment --report-only
```

Expected experiment outputs are `experiment_config.json`, per-run metadata/checkpoints/training CSVs, `evaluation_metrics.csv`, `summary.json`, `comparison.md`, and three charts under `charts/`.

## Results

**Pending final local experiment.**

Validated measurements and selected charts belong in this section after the full equal-budget, multi-seed experiment completes. Smoke-run rewards, progress, and completion rates must not be promoted as learned-policy results.
