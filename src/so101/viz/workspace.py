"""The workspace of `SafeFollower` in the 3D view of Rerun: its edge, the braking and touch zones, the checked points.

    workspace/edge       the bounds that are set: a plane for x, y and z, a cylinder for r
    workspace/braking    the layer inside each bound where the arm slows down (`workspace_limit.brake`), an outline that is
                         filled (`workspace/braking/active`) while that bound slows or stops the arm
    workspace/touch      the thin layer past each bound where only the fingertips may come (`touch_depth`)
    workspace/points     the checked points with their clearance radius, coloured by `WorkspaceStatus.points`

Each one can be hidden in the viewer. `so101.viz.rerun_arm.Visualizer(safety=...)` uses it, and `so101-view-urdf` draws
it from safety.json while you edit that file (see docs/visualization.md).
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr

from so101.kinematics import ArmPoints
from so101.safety import BRAKE_HZ, SafetyLimits, Workspace, WorkspaceLimit
from so101.utils.paths import SAFETY_CONFIG_PATH, pretty

REACH = 0.5  # m: how far a plane is drawn where no other bound ends it
REFERENCE_SPEED = 0.3  # m/s: the braking zone is as thick as the distance where the brake starts at this speed
SHEET = 0.001  # m: how thick a plane is drawn
MIN_POINT = 0.004  # m: the drawn radius of a point without a clearance radius
EDGE_COLOR = (200, 205, 215)
TOUCH_COLOR = (57, 135, 229)
BRAKING_COLOR = (130, 100, 40)
SLOWING_COLOR = (255, 130, 20)
POINT_COLORS = {
    "free": (150, 160, 175),
    "braking": (227, 160, 8),
    "limit": (217, 60, 50),
    "touching": (57, 135, 229),
}
# Only the edge and the bounds that slow the arm are filled: with every layer filled the arm disappears in a box.
FILLED = rr.components.FillMode.TransparentFillMajorWireframe
OUTLINE = rr.components.FillMode.MajorWireframe


@dataclass(frozen=True)
class Layers:
    """Shapes of one zone, by the name of their bound: boxes as (min corner, max corner), cylinders as
    (radius, z from, z to) around the base's z axis. In metres in the base frame."""

    boxes: dict[str, tuple[np.ndarray, np.ndarray]]
    cylinders: dict[str, tuple[float, float, float]]


def braking_distance(limit: WorkspaceLimit) -> float:
    """How far (m) from a bound the brake starts to slow a movement of `REFERENCE_SPEED` straight towards it."""
    return REFERENCE_SPEED / (limit.brake * BRAKE_HZ) if limit.brake else 0.0


def layers(workspace: Workspace, inside: float, past: float) -> Layers:
    """A layer along every bound that is set, from `inside` m before the bound to `past` m behind it."""
    reach = workspace.r_max if workspace.r_max is not None else REACH
    low, high = np.array([-reach, -reach, 0.0]), np.array([reach, reach, REACH])
    axes = {"x": 0, "y": 1, "z": 2}
    for name, axis in axes.items():
        lowest, highest = getattr(workspace, f"{name}_min"), getattr(workspace, f"{name}_max")
        if lowest is not None:
            low[axis], high[axis] = lowest, max(high[axis], lowest + SHEET)
        if highest is not None:
            low[axis], high[axis] = min(low[axis], highest - SHEET), highest

    boxes, cylinders = {}, {}
    for name, axis in axes.items():
        for side, outwards in (("min", -1), ("max", 1)):
            bound = getattr(workspace, f"{name}_{side}")
            if bound is None:
                continue
            begin, end = low.copy(), high.copy()
            ends = bound - outwards * min(inside, high[axis] - low[axis]), bound + outwards * past
            begin[axis], end[axis] = min(ends), max(ends)
            boxes[f"{name}_{side}"] = (begin, end)
    if workspace.r_max is not None:
        cylinders["r_max"] = (max(workspace.r_max - inside, 0.0) if inside else workspace.r_max + past, low[2], high[2])
    if workspace.r_min is not None:
        cylinders["r_min"] = (workspace.r_min + inside if inside else max(workspace.r_min - past, 0.0), low[2], high[2])
    return Layers(boxes, cylinders)


class WorkspaceView:
    """Draws a workspace in a Rerun recording.

    zones: draw the braking and touch zones too, for a `SafeFollower` that brakes. recording: None is the global one.
    """

    def __init__(self, limits: SafetyLimits, zones: bool = True, recording: rr.RecordingStream | None = None):
        self.recording = recording
        self.arm = ArmPoints()
        self._drawn: set[str] = set()
        self.draw(limits, zones)

    def draw(self, limits: SafetyLimits, zones: bool = True) -> None:
        """Draw the zones of `limits`; again after the limits changed."""
        workspace, limit = limits.workspace, limits.workspace_limit
        zones = zones and limit.mode == "slide"
        self._slowed: frozenset[str] = frozenset()
        self._braking = layers(workspace, braking_distance(limit), 0.0) if zones and limit.brake else Layers({}, {})
        touch = layers(workspace, 0.0, limit.touch_depth) if zones and limit.touch_depth else Layers({}, {})
        edge = Layers(layers(workspace, 0.0, SHEET).boxes, layers(workspace, 0.0, 0.0).cylinders)
        self._log("edge", edge, EDGE_COLOR, FILLED, static=True)
        self._log("touch", touch, TOUCH_COLOR, OUTLINE, static=True)
        self._log("braking", self._braking, BRAKING_COLOR, OUTLINE, static=True)
        self._log_active()

    def log(self, q: Mapping[str, float], points: Mapping[str, str] | None = None, slowed: Collection[str] = ()) -> None:
        """Draw the checked points at the joint positions `q` (model radians, by joint name or `"<joint>.pos"`).

        points, slowed: from `SafeFollower.workspace_status()`: the state per point, and the bounds that slow the arm.
        """
        colors = [POINT_COLORS[(points or {}).get(name, "free")] for name in self.arm.names]
        positions = self.arm.position_array(q)
        radii = np.maximum(self.arm.radii, MIN_POINT)
        rr.log(
            "workspace/points",
            rr.Points3D(positions, radii=radii, colors=colors, labels=self.arm.names, show_labels=False),
            recording=self.recording,
        )
        if frozenset(slowed) != self._slowed:
            self._slowed = frozenset(slowed)
            self._log_active()

    def _log_active(self) -> None:
        def slowed(shapes: dict) -> dict:
            return {bound: shape for bound, shape in shapes.items() if bound in self._slowed}

        active = Layers(slowed(self._braking.boxes), slowed(self._braking.cylinders))
        self._log("braking/active", active, SLOWING_COLOR, FILLED)

    def _log(self, zone: str, shapes: Layers, color: tuple, fill, static: bool = False) -> None:

        begins, ends = (np.array([box[i] for box in shapes.boxes.values()]).reshape(-1, 3) for i in (0, 1))
        cylinders = np.array(list(shapes.cylinders.values())).reshape(-1, 3)
        middles = cylinders[:, 1:].mean(axis=1)
        for kind, count, shape in (
            (
                "box",
                len(shapes.boxes),
                rr.Boxes3D(
                    centers=(begins + ends) / 2,
                    half_sizes=(ends - begins) / 2,
                    colors=[color] * len(shapes.boxes),
                    fill_mode=fill,
                    labels=[f"{bound} ({zone})" for bound in shapes.boxes],
                    show_labels=False,
                ),
            ),
            (
                "cylinder",
                len(shapes.cylinders),
                rr.Cylinders3D(
                    centers=np.column_stack([np.zeros((len(cylinders), 2)), middles]),
                    lengths=cylinders[:, 2] - cylinders[:, 1],
                    radii=cylinders[:, 0],
                    colors=[color] * len(shapes.cylinders),
                    fill_mode=fill,
                    labels=[f"{bound} ({zone})" for bound in shapes.cylinders],
                    show_labels=False,
                ),
            ),
        ):
            entity = f"workspace/{zone}/{kind}"
            if count or entity in self._drawn:  # an empty one only to remove what was drawn before
                self._drawn.add(entity)
                rr.log(entity, shape, static=static, recording=self.recording)


class LiveLimits:
    """safety.json, read again when it changes, for `so101-view-urdf`. An invalid file keeps the last valid limits."""

    def __init__(self, path: Path = SAFETY_CONFIG_PATH):
        self.path = path
        self.limits = SafetyLimits.load(path)
        self._changed = self._stamp()

    def _stamp(self) -> int | None:
        return self.path.stat().st_mtime_ns if self.path.exists() else None

    def reload_if_changed(self) -> bool:
        """True when there are new valid limits. An invalid file prints why, once per change."""
        stamp = self._stamp()
        if stamp is None or stamp == self._changed:
            return False
        self._changed = stamp
        try:
            self.limits = SafetyLimits.load(self.path)
        except (ValueError, OSError) as e:
            print(f"Kept the last valid workspace: {e}")
            return False
        print(f"Reloaded {pretty(self.path)}.")
        return True
