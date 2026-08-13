"""Interactive Pyglet demonstration for manual driving and model playback."""

from __future__ import annotations

from pathlib import Path

import pyglet
from pyglet import shapes
from pyglet.window import key

from .environment import DrivingEnv
from .scenarios import StartScenario, nominal_scenario, robustness_scenario
from .track import Gate
from .vehicle import ACTION_CONTROLS, Control

ROOT = Path(__file__).resolve().parents[1]


class DrivingApplication:
    def __init__(
        self,
        track_path: str | Path,
        model_path: str | Path | None = None,
        *,
        expected_variant: str | None = None,
        robustness: bool = False,
        scenario_seed: int = 401,
        visible: bool = True,
    ):
        self.env = DrivingEnv(track_path)
        self.robustness = robustness
        self.scenario_seed = scenario_seed
        self.scenario: StartScenario
        self.observation, _ = self._reset_environment()
        self.window = pyglet.window.Window(
            width=int(self.env.track.width),
            height=int(self.env.track.height),
            caption="AI Driver",
            visible=visible,
        )
        pyglet.gl.glClearColor(25 / 255, 25 / 255, 25 / 255, 1)
        self.batch = pyglet.graphics.Batch()
        self.keys = key.KeyStateHandler()
        self.window.push_handlers(self.keys)
        self.window.push_handlers(self)
        self.agent = self._load_agent(model_path) if model_path else None
        if self.agent is not None and expected_variant is not None and self.agent.variant != expected_variant:
            raise ValueError(f"Loaded {self.agent.variant} checkpoint, not {expected_variant}")
        self.ai_enabled = self.agent is not None
        self.show_sensors = True
        self.completed_episodes = 0
        self.collisions = 0
        self.last_event = "Ready"
        self.last_action = 3

        self._track_shapes: list[object] = []
        self._gate_shapes: list[object] = []
        self._ray_shapes: list[shapes.Line] = []
        self._build_track_shapes()
        self._build_car()
        self._build_overlay()
        self._sync_visuals()
        pyglet.clock.schedule_interval(self.update, self.env.dt)

    @staticmethod
    def _load_agent(model_path: str | Path):
        from .dqn import DQNAgent

        return DQNAgent.load(model_path, epsilon=0.0, resume_training=False)

    def _build_track_shapes(self) -> None:
        for boundary in self.env.track.boundaries:
            for first, second in zip(boundary, boundary[1:]):
                self._track_shapes.append(
                    shapes.Line(*first, *second, thickness=3, color=(225, 225, 225), batch=self.batch)
                )
        for gate in self.env.track.checkpoints:
            self._gate_shapes.append(self._gate_line(gate, (235, 160, 45), 2))
        self._gate_shapes.append(self._gate_line(self.env.track.finish, (65, 220, 100), 4))
        self._track_shapes.append(
            shapes.Circle(*self.env.track.start, radius=7, color=(70, 150, 255), batch=self.batch)
        )

    def _gate_line(self, gate: Gate, color: tuple[int, int, int], width: int) -> shapes.Line:
        return shapes.Line(*gate.start, *gate.end, thickness=width, color=color, batch=self.batch)

    def _build_car(self) -> None:
        car_path = ROOT / "resources" / "car.png"
        image = pyglet.image.load(str(car_path))
        image.anchor_x = image.width // 2
        image.anchor_y = image.height // 2
        self.car_sprite = pyglet.sprite.Sprite(image, batch=self.batch)
        self.car_sprite.scale = self.env.vehicle.config.length / image.width
        for _ in range(8):
            line = shapes.Line(0, 0, 0, 0, thickness=1, color=(80, 200, 255), batch=self.batch)
            line.opacity = 180
            self._ray_shapes.append(line)
        self.current_gate = shapes.Line(0, 0, 0, 0, thickness=5, color=(255, 230, 70), batch=self.batch)

    def _build_overlay(self) -> None:
        self.status_label = pyglet.text.Label(
            "",
            x=16,
            y=int(self.env.track.height) - 18,
            anchor_y="top",
            multiline=True,
            width=650,
            font_size=12,
            color=(240, 240, 240, 255),
            batch=self.batch,
        )
        self.help_label = pyglet.text.Label(
            "Arrows: drive  Space: brake  A: AI/manual  D: sensors  R: reset  Esc: quit",
            x=16,
            y=16,
            font_size=10,
            color=(190, 190, 190, 255),
            batch=self.batch,
        )

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        del modifiers
        if symbol == key.A:
            if self.agent is None:
                self.last_event = "Load a model with --model to enable AI playback"
            else:
                self.ai_enabled = not self.ai_enabled
                self.last_event = "AI playback" if self.ai_enabled else "Manual driving"
        elif symbol == key.D:
            self.show_sensors = not self.show_sensors
        elif symbol == key.R:
            self.observation, _ = self._reset_environment()
            self.last_event = "Episode reset"
        elif symbol == key.ESCAPE:
            self.window.close()

    def _manual_control(self) -> Control:
        throttle = float(self.keys[key.UP]) - float(self.keys[key.DOWN])
        steering = float(self.keys[key.LEFT]) - float(self.keys[key.RIGHT])
        return Control(throttle=throttle, steering=steering, brake=bool(self.keys[key.SPACE]))

    def update(self, dt: float) -> None:
        del dt
        if self.ai_enabled and self.agent is not None:
            action = self.agent.act(self.observation, explore=False)
            self.last_action = action
            result = self.env.step(action)
        else:
            result = self.env.step_control(self._manual_control())
        self.observation, reward, terminated, truncated, info = result
        if terminated or truncated:
            if info["completed"]:
                self.completed_episodes += 1
                self.last_event = f"Completed track (+{reward:.1f})"
            elif info["collision"]:
                self.collisions += 1
                self.last_event = f"Collision ({reward:.1f})"
            else:
                self.last_event = "Episode timed out"
            self.observation, _ = self._reset_environment()
        self._sync_visuals()

    def _reset_environment(self):
        self.scenario = (
            robustness_scenario(self.env, self.scenario_seed)
            if self.robustness
            else nominal_scenario(self.env, self.scenario_seed)
        )
        return self.env.reset(seed=self.scenario_seed, initial_state=self.scenario.state)

    def _sync_visuals(self) -> None:
        state = self.env.state
        self.car_sprite.x = state.x
        self.car_sprite.y = state.y
        self.car_sprite.rotation = -state.heading
        for line, reading in zip(self._ray_shapes, self.env.last_sensor_readings):
            line.x = state.x
            line.y = state.y
            line.x2 = reading.hit[0]
            line.y2 = reading.hit[1]
            line.visible = self.show_sensors
        gate = self.env.progress.next_gate
        if gate is None:
            self.current_gate.visible = False
        else:
            self.current_gate.visible = True
            self.current_gate.x, self.current_gate.y = gate.start
            self.current_gate.x2, self.current_gate.y2 = gate.end
        mode = "AI" if self.ai_enabled else "MANUAL"
        variant = self.agent.variant if self.agent is not None else "none"
        control = ACTION_CONTROLS[self.last_action]
        action_text = f"{self.last_action} (throttle {control.throttle:+.0f}, steer {control.steering:+.0f}, brake {control.brake})"
        scenario_text = (
            f"robustness seed {self.scenario.seed} | lateral {self.scenario.lateral_offset:+.1f} | "
            f"longitudinal {self.scenario.longitudinal_offset:+.1f} | heading {self.scenario.heading_offset:+.1f}°"
            if self.robustness
            else "nominal deterministic start"
        )
        self.status_label.text = (
            f"{self.env.track.name} | {mode} | model {variant} | speed {state.speed:6.1f}\n"
            f"progress {self.env.progress.fraction(state.position) * 100:5.1f}% | "
            f"gate {self.env.progress.next_gate_index + 1}/{len(self.env.track.gates)} | "
            f"collisions {self.collisions} | completions {self.completed_episodes}\n"
            f"action {action_text} | {self.last_event}\n{scenario_text}"
        )

    def on_draw(self) -> None:
        self.window.clear()
        self.batch.draw()

    def run(self) -> None:
        pyglet.app.run()


def run(
    track_path: str | Path,
    model_path: str | Path | None = None,
    expected_variant: str | None = None,
    robustness: bool = False,
    scenario_seed: int = 401,
) -> None:
    DrivingApplication(
        track_path,
        model_path,
        expected_variant=expected_variant,
        robustness=robustness,
        scenario_seed=scenario_seed,
    ).run()
