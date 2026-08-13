# Training and evaluation methodology

## Experimental question

Does adding limited next-gate context improve DQN learning efficiency and driving performance compared with ray sensors and speed alone under an equal training budget?

This is a controlled state-representation ablation. Network depth, optimizer, rewards, actions, tracks, episode budgets, seed schedules, replay behavior, and evaluation protocol are held constant.

## Environment

`DrivingEnv` is a deterministic, headless simulation shared by training, evaluation, and interactive playback. A state contains position, heading, and signed speed. The vehicle uses fixed-step motion at 30 Hz, and long movements are divided into substeps before collision checks to prevent boundary tunneling.

Tracks are versioned JSON files containing opposing boundary polylines, a start pose, ordered checkpoints, and a finish gate. A lap completes only after every gate is crossed in the intended order and direction. Continuous progress within each leg is:

`(crossed gates + clipped approach fraction to the next gate) / total gates`

The approach fraction compares current distance to the next gate with the distance at the beginning of the leg. Evaluation records the maximum progress reached so a later collision does not erase how far the policy drove.

### Action space

| Action | Control |
| ---: | --- |
| 0 | Throttle + steering `+1` |
| 1 | Straight throttle |
| 2 | Throttle + steering `-1` |
| 3 | Coast |
| 4 | Brake |

### Reward and termination

| Component | Value |
| --- | ---: |
| Step cost | `-0.01` |
| Progress delta scale | `10.0` |
| Ordered checkpoint | `+5.0` |
| Full completion | `+50.0` |
| Collision | `-25.0` |
| Reverse gate crossing | `-5.0` |
| Stalled progress | `-5.0` |

Episodes terminate on completion or collision and truncate at the stall or step limit.

## Observation variants

Eight rays sample forward, diagonal, lateral, and rear directions up to 400 pixels. Distances are normalized by that maximum.

### Sensor-only

`sensor_only` receives nine values:

1. eight normalized ray distances; and
2. signed speed divided by maximum forward speed.

### Track-aware

`track_aware` receives the same nine values plus:

1. shortest signed heading error to the next gate center, divided by 180 degrees; and
2. distance to that center, normalized by track diagonal and clipped at one.

The extra values expose only local next-gate context, not the complete route.

## DQN configuration

| Setting | Final portfolio value |
| --- | ---: |
| Hidden layers | `64, 64` ReLU |
| Outputs | `5` linear Q-values |
| Optimizer | Adam |
| Learning rate | `0.001` |
| Loss | Huber |
| Discount | `0.99` |
| Replay capacity | `50,000` |
| Replay warm-up | `2,000` transitions |
| Batch size | `64` |
| Epsilon | `1.0` → `0.05`, multiplied by `0.9995` per update |
| Target synchronization | Every `1,000` updates |
| Episodes per run | `2,000` |
| Maximum steps per episode | `1,500` |

The online network chooses actions and receives minibatch updates. A separately synchronized target network supplies bootstrap values. Replay sampling uses a seeded fixed-capacity ring buffer. Training uses epsilon-greedy exploration; formal DQN evaluation always uses greedy `explore=False` actions.

## Tracks and leakage control

### Training

- `tracks/train/chicane.json`
- `tracks/train/oval.json`
- `tracks/train/rectangle.json`

Training rotates through these three layouts. Periodic validation and best-checkpoint selection accept only these exact curated paths.

### Development evaluation

- `tracks/eval/held_out_s_bend.json`
- `tracks/eval/development_road_course.json`

The S-bend was held out from training but inspected during development. The larger road course was also available for development evaluation. Neither can enter training, validation, early stopping, or checkpoint selection.

### Blind final evaluation

- `tracks/final/final_road_course.json`

This circuit was protected from learned-policy training, checkpoint selection, smoke tests, and development playback. `compare.py` required `--include-final-test`, standalone evaluation required `--split final_blind`, and trained playback required an explicit final-test flag. All six training/model-selection runs completed before the first learned-policy evaluation on this circuit.

`validate_tracks.py` checks all curated geometry without running a model: dimensions, start bounds, nonzero and distinct gates, boundary self-intersection, endpoint coverage, and opposing-boundary span.

## Checkpoint and resume design

Each run maintains two roles:

- `checkpoint/latest/` contains online and target networks, optimizer state, replay contents and RNG, agent RNG, epsilon, counters, next episode, elapsed time, and model-selection state.
- `checkpoint/best/` contains the strongest validated online policy and selection metadata without duplicating replay memory.

Every 25 completed episodes—and at the final episode—the greedy policy runs one nominal validation episode on each training track using fixed seeds. Candidates are ranked lexicographically by completion rate, mean maximum progress, mean reward, then lower successful completion steps.

An interrupted run resumes from `latest`; evaluation and playback use `best`. This distinction mattered in the completed experiment: all six final policies were weaker than an earlier selected checkpoint under the predefined validation ranking.

## Evaluation protocol

### Nominal

Nominal evaluation uses the exact configured start pose. Greedy inference is deterministic, so the same checkpoint and start produce the same trajectory by design.

### Robustness

Robustness evaluation preserves greedy inference while perturbing only the initial pose:

- longitudinal offset: up to ±10 pixels;
- lateral offset: up to ±20 pixels; and
- heading offset: up to ±5 degrees.

Candidate starts are generated by seed and rejected if the vehicle intersects geometry/bounds or begins too far toward the first gate. Scenario coordinates and offsets are recorded. The same track and scenario seed produce the same initial state for every policy; the random baseline uses a separate action seed.

### Seeds and budgets

| Purpose | Seeds / count |
| --- | --- |
| DQN training | `7`, `17`, `27` per variant |
| Nominal evaluation | `101`, `202`, `303`; 3 episodes per track |
| Robustness evaluation | `401`–`405`; 5 episodes per track |
| Training runs | 6 |
| Logical training episodes | 12,000 |

## Metric definitions

| Metric | Definition |
| --- | --- |
| Completion rate | Completed episodes divided by evaluated episodes |
| Maximum progress | Highest ordered-gate progress reached in an episode |
| Mean / median progress | Aggregate of episode maximum progress |
| Worst-case robustness progress | Minimum maximum-progress value in a robustness group |
| Collision / stall rate | Fraction ending by that condition |
| Episode reward | Sum of environment rewards |
| Completion steps | Action count among successful episodes only |
| Simulated completion time | Completion steps × `1/30` second; not wall-clock time |

The learning-efficiency threshold is the **first training episode whose maximum ordered-gate progress reaches at least 75%**. It does not require the episode to complete; a policy may cross that threshold and collide later.

## Completed experiment

Across six independent 2,000-episode runs, the experiment processed **2,062,856 environment steps** and **2,050,862 network updates**. The sum of per-run recorded training time is **5.43 hours**. This is an aggregate of persisted run timers, not a claim of uninterrupted elapsed duration; one run resumed after a Windows restart.

### Training mastery and robustness

| Policy | Nominal completion | Nominal progress | Robustness completion | Robustness progress |
| --- | ---: | ---: | ---: | ---: |
| Sensor-only | **100.0%** | **100.0%** | **82.2%** | 87.8% |
| Track-aware | **100.0%** | **100.0%** | **84.4%** | 91.4% |
| Random | 0.0% | 14.7% | 0.0% | 17.1% |

Both learned representations mastered all nominal training layouts and usually retained completion under the bounded perturbation protocol.

![Training completion under nominal and perturbed starts](images/training-robustness-completion.png)

### Sample efficiency

| Variant | Seed 7 | Seed 17 | Seed 27 | Mean steps to 75% |
| --- | ---: | ---: | ---: | ---: |
| Sensor-only | 7,649 | 6,771 | 6,285 | **6,902** |
| Track-aware | 11,382 | 16,580 | 12,907 | **13,623** |

Sensor-only reached the predefined progress threshold in approximately half the environment steps on average under this setup. This is evidence about this controlled experiment, not a universal ranking of observation designs.

![Sample efficiency across all three training seeds](images/sample-efficiency.png)

### Development transfer

| Policy | Nominal completion | Mean progress | Mean reward |
| --- | ---: | ---: | ---: |
| Sensor-only | **33.3%** | **64.0%** | **26.93** |
| Track-aware | 0.0% | 26.5% | -7.03 |
| Random | 0.0% | 17.0% | -20.10 |

The simpler representation transferred more effectively to the inspected S-bend and development road course. The experiment does not prove the mechanism behind that difference.

### Blind final test

| Policy | Nominal completion | Nominal mean progress | Robustness mean progress |
| --- | ---: | ---: | ---: |
| Sensor-only | 0.0% | **15.3%** | 11.6% |
| Track-aware | 0.0% | 13.2% | **13.4%** |
| Random | 0.0% | 5.0% | 6.5% |

Neither DQN completed the substantially more complex blind circuit. Both advanced farther than random nominally, establishing the current limit of zero-shot generalization from three fixed training layouts.

![Mean progress on the development and blind circuits](images/generalization-progress.png)

### Best-checkpoint selection

| Run | Best validation episode | Final episode weaker than best |
| --- | ---: | --- |
| Sensor-only · seed 7 | 450 | Yes |
| Sensor-only · seed 17 | 475 | Yes |
| Sensor-only · seed 27 | 250 | Yes |
| Track-aware · seed 7 | 1,400 | Yes |
| Track-aware · seed 17 | 1,025 | Yes |
| Track-aware · seed 27 | 950 | Yes |

Every strongest validated policy appeared before episode 2,000. Periodic deterministic validation therefore protected the comparison from selecting a weaker late-training snapshot.

![Best validation checkpoint timing](images/best-checkpoint-timing.png)

## Result integrity and provenance

The raw experiment remains ignored and unchanged under `results/final-portfolio-experiment`. During `sensor_only-seed-27`, process restart produced 22 equivalent duplicate CSV rows for logical episodes 1425–1446. All substantive fields match; only `elapsed_seconds` differs slightly.

Derived reporting now sorts by episode, retains the first recorded row for an equivalent duplicate, and fails loudly if any substantive field conflicts. The canonical public view therefore contains exactly 2,000 logical episodes per run without rewriting raw evidence.

The original evaluation CSV predates explicit training-seed columns. Its six DQN blocks match the configured runner order exactly, allowing report ingestion to derive `source_run`, `training_seed`, and `checkpoint_role=best` without reevaluating the blind circuit. Future evaluation rows write those fields directly. The compact [evaluation-by-run.csv](results/evaluation-by-run.csv) exposes that attribution.

## Reproduction and reporting

Run automated verification:

```powershell
python -m pytest -q
python validate_tracks.py
```

Run the same complete experiment configuration. This command trains new models and explicitly includes the final circuit after all training runs finish:

```powershell
python compare.py --profile portfolio --seeds 7 17 27 --evaluation-seeds 101 202 303 --robustness-seeds 401 402 403 404 405 --episodes-per-track 3 --robustness-episodes-per-track 5 --include-final-test --device auto --output results/final-portfolio-experiment
```

Regenerate reports from completed artifacts without training:

```powershell
python compare.py --output results/final-portfolio-experiment --report-only
python publish_results.py --experiment results/final-portfolio-experiment
```

The tracked evidence set contains [final-results.json](results/final-results.json), [evaluation-by-run.csv](results/evaluation-by-run.csv), and four focused charts. Large `.keras` models, replay buffers, optimizer state, and raw training metrics remain local.
