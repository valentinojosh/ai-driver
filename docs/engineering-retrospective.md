# Engineering retrospective

AI Driver evolved from an interactive prototype into a simulation and experiment that can be tested without a display. The most consequential change was separating deterministic vehicle/environment logic from Pyglet rendering. Manual control and learned policies now share the same physics, while training avoids window creation entirely.

Movement substeps prevent a fast car from crossing a thin boundary between collision checks. Ordered gates provide both a completion contract and a continuous, reproducible progress measure. Eight ray sensors remain independent of rendering, and the two extra gate-relative values make it possible to test a focused observation-design hypothesis instead of comparing unrelated algorithms.

The experiment design treats reproducibility as part of the product: tracks are split explicitly, random sources are seeded where practical, checkpoints preserve replay and counters, evaluation disables exploration, and outputs contain both raw episode records and aggregates. The final conclusions remain intentionally open until equal-budget local runs across multiple seeds supply evidence.
