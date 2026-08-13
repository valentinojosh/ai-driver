# Engineering retrospective

## From interactive prototype to controlled experiment

AI Driver began as an interactive driving prototype with custom geometry, ray sensors, and a neural-network scaffold. The final system turns those ingredients into a testable reinforcement-learning project: a deterministic environment API, shared manual/agent physics, reproducible DQN training, explicit model selection, multi-seed evaluation, and publication-quality result processing.

Separating simulation from Pyglet was the enabling architectural decision. Training can now run headlessly, while playback visualizes the same state transitions and collision rules. Movement substeps prevent high-speed boundary tunneling. Ordered gates establish a completion contract and continuous progress measure. Curated-track validation catches malformed boundaries and checkpoint gaps before an experiment starts.

## Reproducibility as an engineering feature

The final pipeline treats reproducibility as part of the product rather than a note added afterward:

- Training, replay sampling, evaluation scenarios, and the random baseline use explicit seeds.
- `checkpoint/latest` preserves networks, optimizer, replay, counters, exploration state, and RNG state for exact resume.
- `checkpoint/best` preserves the strongest policy selected only by deterministic training-track validation.
- Development layouts cannot enter model selection, and the blind final circuit requires explicit opt-in.
- Raw episode/evaluation rows remain available while compact derived artifacts support review.
- Resume duplicates are normalized only after substantive equivalence is verified; conflicting evidence raises an error.

This design proved useful during the final experiment. A Windows restart interrupted one run, which resumed successfully. All six runs also reached their strongest validated policy before their final episode, confirming the value of separating “latest” from “best.”

## What the experiment taught

Both representations achieved 100% nominal completion on the three training tracks and exceeded 80% completion under bounded initial-pose perturbations. The controlled comparison also produced three practical findings.

First, additional state was not automatically better. Sensor-only reached the 75% maximum-progress threshold in about 6.9k environment steps on average, versus 13.6k for track-aware, and transferred more effectively to the development layouts. One possible interpretation is that the compact observation encouraged geometry-reactive behavior while next-gate features made specialization easier. The experiment identifies the difference but does not prove that mechanism.

Second, validation-based model selection was essential. Strong policies appeared well before episode 2,000 in every run, so selecting the last snapshot would have understated what each training process learned.

Third, mastery of three fixed layouts did not automatically produce full zero-shot completion on a substantially more complex blind circuit. Both DQNs progressed farther than random, but neither completed the lap. The strongest next step is therefore broader experience, not simply extending the same training runs.

## AI Driver 2.0

### Diverse and procedural training

A second iteration would prioritize environment diversity. Procedural layouts could vary road width, corner radius, straight length, left/right sequencing, chicanes, checkpoint placement, and starting pose. Domain randomization would expose the policy to a distribution of geometry, while a curriculum could introduce complexity gradually. The goal would be to reward reusable driving behavior instead of specialization to three circuits.

### PPO

Proximal Policy Optimization directly learns a policy and limits how aggressively that policy changes between updates, helping make reinforcement-learning optimization more stable. It could support a richer policy than the current discrete value-based controller, but it would not automatically solve generalization; track diversity and evaluation discipline would still matter.

### SAC and continuous control

Soft Actor-Critic is an off-policy actor-critic algorithm suited to continuous control and explicitly encourages useful exploration through an entropy objective. A SAC-based version could replace five discrete actions with continuous steering, throttle, and braking. That would make corner entry, speed control, and recovery behavior more physically expressive.

### Memory only if evidence supports it

Repeated nominal trajectories are expected from a deterministic memoryless policy given the same initial state. Recurrence or an LSTM should be introduced only if future experiments show that temporal history resolves partial observability that the current state cannot.

## Conclusion

The project demonstrates the full engineering loop: build a simulator, define a controlled hypothesis, implement reproducible learning and model selection, protect evaluation splits, recover from interruption, publish the evidence, and use the result to choose the next architecture deliberately.

Increasing training duration alone is not the most promising path to stronger zero-shot generalization. AI Driver 2.0 would prioritize diverse environments and richer policy learning before increasing compute.
