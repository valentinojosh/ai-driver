# Engineering retrospective

AI Driver evolved from an interactive prototype into a simulation and experiment that can be tested without a display. The most consequential change was separating deterministic vehicle/environment logic from Pyglet rendering. Manual control and learned policies now share the same physics, while training avoids window creation entirely.

Movement substeps prevent a fast car from crossing a thin boundary between collision checks. Ordered gates provide both a completion contract and a continuous, reproducible progress measure. Eight ray sensors remain independent of rendering, and the two extra gate-relative values make it possible to test a focused observation-design hypothesis instead of comparing unrelated algorithms.

The experiment design treats reproducibility as part of the product: tracks are split explicitly, random sources are seeded where practical, checkpoints preserve replay and counters, evaluation disables exploration, and outputs contain both raw episode records and aggregates. A geometry audit also established an automated invariant that every curated gate connects opposing corridor boundaries rather than leaving a traversable gap.

DQN training can move through a strong policy region and later regress. The pipeline handles that as a model-selection problem: the latest checkpoint remains resumable, while deterministic training-track validation preserves the strongest policy separately. This did not require changing the DQN algorithm or tuning toward a preferred outcome.

Formal nominal evaluation remains deterministic. A separate robustness mode produces legitimate alternate trajectories by changing only a collision-checked, seeded initial pose; it never injects random actions into a learned policy. Development generalization remains inspectable, while a separate road course is gated as a one-time blind final test. That separation prevents repeated development feedback from being mistaken for unseen-test evidence. The final conclusions remain intentionally open until equal-budget local runs across multiple seeds supply evidence.
