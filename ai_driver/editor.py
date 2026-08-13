"""Pyglet track editor for boundaries, start pose, finish, and progress gates."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pyglet
from pyglet import shapes
from pyglet.window import key, mouse

from .geometry import distance
from .track import Gate, TrackData, load_track

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "tracks" / "custom" / "custom.json"


def catmull_rom(points: list[tuple[float, float]], samples_per_segment: int = 10) -> list[tuple[float, float]]:
    """Smooth a drawn polyline and return the geometry that will be saved and simulated."""
    if len(points) < 4:
        return points.copy()
    values = np.asarray(points, dtype=float)
    padded = np.vstack([values[0], values, values[-1]])
    smoothed: list[tuple[float, float]] = []
    for index in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[index - 1 : index + 3]
        for t in np.linspace(0.0, 1.0, samples_per_segment, endpoint=False):
            point = 0.5 * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
            smoothed.append((float(point[0]), float(point[1])))
    smoothed.append(points[-1])
    return smoothed


class TrackEditor:
    MODES = {key.B: "boundary", key.P: "start", key.F: "finish", key.C: "checkpoint"}

    def __init__(self, output: Path, width: int = 1600, height: int = 900, *, visible: bool = True):
        self.output = output
        self.width = width
        self.height = height
        self.window = pyglet.window.Window(width, height, caption="AI Driver Track Editor", visible=visible)
        pyglet.gl.glClearColor(25 / 255, 25 / 255, 25 / 255, 1)
        self.batch = pyglet.graphics.Batch()
        self.boundaries: list[list[tuple[float, float]]] = []
        self.start: tuple[float, float] | None = None
        self.start_heading = 0.0
        self.finish: Gate | None = None
        self.checkpoints: list[Gate] = []
        self.mode = "boundary"
        self.pending_point: tuple[float, float] | None = None
        self.current_points: list[tuple[float, float]] = []
        self.drawing = False
        self.status = "Draw a boundary with the left mouse button"
        self.geometry_shapes: list[object] = []
        self.preview_shapes: list[object] = []
        self.status_label = pyglet.text.Label(
            "", x=14, y=height - 14, anchor_y="top", font_size=12, color=(245, 245, 245, 255), batch=self.batch
        )
        self.help_label = pyglet.text.Label(
            "B boundary | P start+heading | F finish gate | C checkpoint | S save | L load | Z undo | R reset",
            x=14, y=14, font_size=10, color=(190, 190, 190, 255), batch=self.batch
        )
        self.window.push_handlers(self)
        self._refresh()

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        del modifiers
        if symbol in self.MODES:
            self.mode = self.MODES[symbol]
            self.pending_point = None
            self.status = self._mode_instruction()
        elif symbol == key.S:
            self.save()
        elif symbol == key.L:
            self.load()
        elif symbol == key.Z:
            self.undo()
        elif symbol == key.R:
            self.reset()
        elif symbol == key.ESCAPE:
            self.window.close()
        self._refresh()

    def _mode_instruction(self) -> str:
        return {
            "boundary": "Drag to draw one boundary polyline",
            "start": "Click the start position, then click its driving direction",
            "finish": "Click both endpoints of the finish gate",
            "checkpoint": "Click both endpoints of the next ordered checkpoint",
        }[self.mode]

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int) -> None:
        del modifiers
        if button != mouse.LEFT:
            return
        point = (float(x), float(y))
        if self.mode == "boundary":
            self.drawing = True
            self.current_points = [point]
            return
        if self.pending_point is None:
            self.pending_point = point
            if self.mode == "start":
                self.start = point
            self.status = "Click the second point"
        else:
            if distance(self.pending_point, point) < 5.0:
                self.status = "Points must be at least 5 pixels apart"
                return
            if self.mode == "start":
                dx, dy = point[0] - self.pending_point[0], point[1] - self.pending_point[1]
                self.start_heading = math.degrees(math.atan2(dy, dx))
            elif self.mode == "finish":
                self.finish = Gate(self.pending_point, point)
            else:
                self.checkpoints.append(Gate(self.pending_point, point))
            self.pending_point = None
            self.mode = "boundary"
            self.status = "Geometry recorded; boundary mode restored"
        self._rebuild_geometry()
        self._refresh()

    def on_mouse_drag(self, x: float, y: float, dx: float, dy: float, buttons: int, modifiers: int) -> None:
        del dx, dy, modifiers
        if self.mode != "boundary" or not self.drawing or not (buttons & mouse.LEFT):
            return
        point = (float(x), float(y))
        if distance(self.current_points[-1], point) >= 5.0:
            previous = self.current_points[-1]
            self.current_points.append(point)
            self.preview_shapes.append(
                shapes.Line(*previous, *point, thickness=2, color=(140, 140, 140), batch=self.batch)
            )

    def on_mouse_release(self, x: float, y: float, button: int, modifiers: int) -> None:
        del x, y, modifiers
        if button != mouse.LEFT or not self.drawing:
            return
        self.drawing = False
        if len(self.current_points) >= 2:
            self.boundaries.append(catmull_rom(self.current_points))
            self.status = f"Boundary {len(self.boundaries)} added"
        self.current_points = []
        self._clear_shapes(self.preview_shapes)
        self._rebuild_geometry()
        self._refresh()

    @staticmethod
    def _clear_shapes(items: list[object]) -> None:
        for item in items:
            item.delete()
        items.clear()

    def _rebuild_geometry(self) -> None:
        self._clear_shapes(self.geometry_shapes)
        for boundary in self.boundaries:
            for first, second in zip(boundary, boundary[1:]):
                self.geometry_shapes.append(
                    shapes.Line(*first, *second, thickness=3, color=(230, 230, 230), batch=self.batch)
                )
        for gate in self.checkpoints:
            self.geometry_shapes.append(
                shapes.Line(*gate.start, *gate.end, thickness=2, color=(235, 160, 45), batch=self.batch)
            )
        if self.finish:
            self.geometry_shapes.append(
                shapes.Line(*self.finish.start, *self.finish.end, thickness=4, color=(65, 220, 100), batch=self.batch)
            )
        if self.start:
            self.geometry_shapes.append(
                shapes.Circle(*self.start, radius=7, color=(70, 150, 255), batch=self.batch)
            )
            end = (
                self.start[0] + math.cos(math.radians(self.start_heading)) * 45,
                self.start[1] + math.sin(math.radians(self.start_heading)) * 45,
            )
            self.geometry_shapes.append(
                shapes.Line(*self.start, *end, thickness=3, color=(70, 150, 255), batch=self.batch)
            )

    def save(self) -> None:
        if not self.boundaries or self.start is None or self.finish is None:
            self.status = "Save requires boundaries, a start pose, and a finish gate"
            return
        if distance(self.start, self.finish.center) < 20.0:
            self.status = "Finish must be distinct from the start"
            return
        track = TrackData(
            identifier=self.output.stem,
            name=self.output.stem.replace("_", " ").title(),
            width=self.width,
            height=self.height,
            boundaries=self.boundaries,
            start=self.start,
            start_heading=self.start_heading,
            finish=self.finish,
            checkpoints=self.checkpoints,
        )
        track.save(self.output)
        self.status = f"Saved {self.output.relative_to(ROOT) if self.output.is_relative_to(ROOT) else self.output}"

    def load(self) -> None:
        if not self.output.exists():
            self.status = f"No track found at {self.output}"
            return
        track = load_track(self.output)
        self.width = int(track.width)
        self.height = int(track.height)
        self.boundaries = track.boundaries
        self.start = track.start
        self.start_heading = track.start_heading
        self.finish = track.finish
        self.checkpoints = track.checkpoints
        self.pending_point = None
        self.status = f"Loaded {track.name}"
        self._rebuild_geometry()

    def undo(self) -> None:
        if self.checkpoints:
            self.checkpoints.pop()
            self.status = "Removed last checkpoint"
        elif self.boundaries:
            self.boundaries.pop()
            self.status = "Removed last boundary"
        else:
            self.status = "Nothing to undo"
        self._rebuild_geometry()

    def reset(self) -> None:
        self.boundaries.clear()
        self.start = None
        self.start_heading = 0.0
        self.finish = None
        self.checkpoints.clear()
        self.pending_point = None
        self.current_points.clear()
        self.drawing = False
        self.mode = "boundary"
        self.status = "Editor reset"
        self._clear_shapes(self.preview_shapes)
        self._rebuild_geometry()

    def _refresh(self) -> None:
        self.status_label.text = (
            f"Mode: {self.mode.upper()} | boundaries {len(self.boundaries)} | checkpoints {len(self.checkpoints)}\n"
            f"{self.status}"
        )

    def on_draw(self) -> None:
        self.window.clear()
        self.batch.draw()

    def run(self) -> None:
        pyglet.app.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an AI Driver track")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    TrackEditor(output).run()


if __name__ == "__main__":
    main()
