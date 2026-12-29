"""Reject or limit unsafe control inputs before they reach the arm, real or simulated.

`SafeFollower` wraps any `so101.robot.Follower` (`RealFollower`, `MujocoFollower`) and is a `Follower` itself. On each
`send_action` it validates the whole action, clamps every joint to its soft limits, limits the change per command, keeps
the arm inside the Cartesian workspace (e.g. above the table) by sliding along its edge, and only then forwards it. With
`brake=True` it also slows the arm down near that edge, and lets the fingertips go a little past it, slowly.
Joint values are model radians, the so101 standard (see docs/units-and-joints.md).

    with SafeFollower(MujocoFollower(viewer=True)) as robot:
        robot.send_action({"elbow_flex.pos": 3.0})   # moves at most max_step, towards the soft limit
        robot.last_clipped                           # {"elbow_flex.pos": (3.0, 0.17)}

A task can narrow the workspace for itself, never widen it: `SafeFollower(robot, workspace=Workspace(z_min=0.05))`.

`disconnect()` first moves the arm to `rest_pose` (`rest()`, through the same clamp and step limit) and only then turns
the torque off, so the real arm doesn't drop.

The limits come from so101_config/safety.json, created from the package defaults (so101/defaults/safety.json) on
first use, and must lie inside the joint ranges of the follower URDF in use. See docs/safety.md for what this does and
does not protect against.

Plain Python, numpy and scipy (the workspace check uses `so101.kinematics`, which reads the follower URDF in use with
yourdfpy, or the copy shipped in the package when the stock URDFs have not been fetched): no lerobot or mujoco import,
so all of it is unit-testable without hardware.
"""

import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from numbers import Real
from pathlib import Path
from typing import Any, Self

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from so101.conventions import JOINTS
from so101.kinematics import Arm, ArmPoint, ArmPoints, active_arm
from so101.utils.paths import SAFETY_CONFIG_PATH, SAFETY_DEFAULTS_PATH, pretty
from so101.viz.config import ensure_user_config, merge_defaults

SUFFIX = ".pos"
WARN_INTERVAL_S = 1.0
# m per checked point: how much "further outside the workspace" still counts as no worse. The URDF's rounded angles (3.14159 for pi) tilt
# the axes a little, so e.g. panning under the table changes the excess by ~0.2 µm.
WORKSPACE_TOLERANCE = 1e-6
# At the edge of the workspace: slide along it, or hold every joint in the action (`WorkspaceLimit.mode`).
WORKSPACE_MODES = ("slide", "hold")
# What "nearest" means when sliding (`WorkspaceSlider`), next to the distance between the tips in metres:
SLIDE_LEVER = 0.03  # m per radian of difference in the gripper's orientation
SLIDE_JOINT_WEIGHT = 0.003  # m per radian of difference in a joint
SLIDE_ITERATIONS = 12
SLIDE_BUDGET_S = 0.015  # the longest a command may search, about half a period at 30 Hz
SLIDE_REACH_MIN = 1 / 16  # after a search ran out of time, the next one covers half the step, down to this part of it
SLIDE_NEAR = 0.12  # m: points further than this from a bound can't reach it in one step of the search
SLIDE_MARGIN = 2e-6  # m: how far inside a bound the search aims, so rounding doesn't put the answer outside
GRIPPER_BISECTIONS = 12
BRAKE_HZ = 30.0  # the command rate `WorkspaceLimit.brake` is given for; it is scaled to the actual rate
# Close to a bound no arm joint of a braking arm is faster than BRAKE_JOINT_SPEED (rad/s), plus BRAKE_JOINT_GAIN (rad/s
# per m) times the distance left. A point that moves away counts only when at least BRAKE_AWAY of its movement is
# straight away from the bound: a fast swing along the edge that rises a little still makes the arm dip.
BRAKE_JOINT_SPEED = 1.0
BRAKE_JOINT_GAIN = 30.0
BRAKE_AWAY = 0.3
# Past a bound the fingertips press slowly or not at all: along it at TOUCH_SLOW (m/s) or less they may go the whole
# `touch_depth` past it, from TOUCH_FAST none of it. They come back at TOUCH_RETREAT (m/s), and may go in again when the
# speed along the bound has been low for a while: the highest one is forgotten with a time constant of TOUCH_CALM (s).
TOUCH_SLOW = 0.05
TOUCH_FAST = 0.10
TOUCH_RETREAT = 0.10
TOUCH_CALM = 0.15
TOUCH_CLOSED = 1e-3  # rad per command: closing less than this is stuck, so the arm is lifted
# `WorkspaceStatus`: a point closer to a bound than AT_LIMIT (m) is at it, a fingertip further past it touches.
AT_LIMIT = 1e-3
SETTLED = 2e-3  # rad per command: the arm has stopped
# When the arm has settled more than DETOUR_DISTANCE (m) from the request, it looks for a place at most DETOUR_GAIN
# times as far away. It looks again when an arm joint of the request has moved by more than DETOUR_MOVED (rad).
DETOUR_DISTANCE = 0.02
DETOUR_GAIN = 0.7
DETOUR_MOVED = 0.02
# Commands per second while moving to the rest pose. With the default max_step of 0.17 rad that is at most ~1.7 rad/s
# (~100 deg/s); every joint gets there within the default 5 s timeout from anywhere inside the soft limits.
REST_HZ = 10.0
# rad: how far inside the soft limits `save_rest_pose` stores a measured joint that is outside them.
REST_MARGIN = 0.02

log = logging.getLogger(__name__)


class UnsafeActionError(ValueError):
    """The action was rejected as a whole; nothing was sent to the robot."""


def _finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class Workspace:
    """Where every checked point of the arm (`so101.kinematics.ArmPoints`) must stay, in metres in the base frame.

    The base frame has base_link at the origin, x forward, z up; the table is z = 0. `r` is the horizontal distance
    from the base's z axis, sqrt(x² + y²). Each bound is optional: None means no limit.
    """

    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    z_min: float | None = None
    z_max: float | None = None
    r_min: float | None = None
    r_max: float | None = None

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            if not _finite(value):
                raise ValueError(f"workspace.{f.name}: expected a finite number or null, got {value!r}")
            if f.name.startswith("r_") and value < 0:
                raise ValueError(f"workspace.{f.name}: a radius cannot be negative, got {value!r}")
            object.__setattr__(self, f.name, float(value))
        for axis in "xyzr":
            lower, upper = getattr(self, f"{axis}_min"), getattr(self, f"{axis}_max")
            if lower is not None and upper is not None and lower >= upper:
                raise ValueError(f"workspace: {axis}_min {lower} must be below {axis}_max {upper}")

    @classmethod
    def from_dict(cls, data: Mapping) -> "Workspace":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"workspace: unknown keys {unknown}; expected some of {sorted(names)}")
        return cls(**data)

    @property
    def bounded(self) -> bool:
        """True when at least one bound is set."""
        return any(getattr(self, f.name) is not None for f in fields(self))

    def excess(self, point: Sequence[float], radius: float = 0.0) -> float:
        """How far a sphere of `radius` around `point` sticks out of the workspace, summed over the bounds (0 = inside)."""
        x, y, z = (float(v) for v in point)
        total = 0.0
        for value, lower, upper in (
            (x, self.x_min, self.x_max),
            (y, self.y_min, self.y_max),
            (z, self.z_min, self.z_max),
            (math.hypot(x, y), self.r_min, self.r_max),
        ):
            if lower is not None:
                total += max(0.0, lower - (value - radius))
            if upper is not None:
                total += max(0.0, value + radius - upper)
        return total

    def contains(self, point: Sequence[float], radius: float = 0.0) -> bool:
        return self.excess(point, radius) == 0.0

    def arm_excess(
        self, positions: Mapping[str, Sequence[float]], points: Mapping[str, ArmPoint] | None = None
    ) -> float:
        """`excess` summed over the arm points from `ArmPoints.positions`, each with its clearance radius.

        points: the arm's points, for their radii (`ArmPoints.points`); defaults to those of the arm in use.
        """
        points = points if points is not None else active_arm().points
        if not positions:
            return 0.0
        xyz = np.array(list(positions.values()), dtype=float)
        radii = np.array([points[name].radius for name in positions])
        x, y, z = xyz.T
        total = 0.0
        for values, lower, upper in (
            (x, self.x_min, self.x_max),
            (y, self.y_min, self.y_max),
            (z, self.z_min, self.z_max),
            (np.hypot(x, y), self.r_min, self.r_max),
        ):
            if lower is not None:
                total += float(np.maximum(lower - (values - radii), 0.0).sum())
            if upper is not None:
                total += float(np.maximum(values + radii - upper, 0.0).sum())
        return total

    def tightened(self, other: "Workspace | None") -> "Workspace":
        """The intersection of this workspace and `other`: every bound is the stricter of the two.

        A task uses this to narrow the workspace from safety.json for itself; it can never widen it. Raises a
        ValueError when the two do not overlap.
        """
        if other is None:
            return self
        values = {}
        for axis in "xyzr":
            lowers = [v for v in (getattr(self, f"{axis}_min"), getattr(other, f"{axis}_min")) if v is not None]
            uppers = [v for v in (getattr(self, f"{axis}_max"), getattr(other, f"{axis}_max")) if v is not None]
            values[f"{axis}_min"] = max(lowers) if lowers else None
            values[f"{axis}_max"] = min(uppers) if uppers else None
        return Workspace(**values)


def leaves_workspace(
    previous: Mapping[str, float], requested: Mapping[str, float], workspace: Workspace, arm: ArmPoints | None = None
) -> bool:
    """True when moving from the joint targets `previous` to `requested` must be held: the move takes an arm point out
    of `workspace`, or further out when the arm is already outside it (e.g. at connect). Moves back in pass.

    Both are complete joint positions in model radians, keyed by joint name or `"<joint>.pos"`. This is the single
    rule `SafeFollower` applies; a task that keeps its own targets (e.g. so101-rl's ReachIO) calls it too, so
    `SafeFollower` never has to hold that task's commands.
    """
    if not workspace.bounded:
        return False
    arm = arm if arm is not None else ArmPoints()
    after = workspace.arm_excess(arm.positions(requested), arm.points)
    if after == 0.0:
        return False
    tolerance = WORKSPACE_TOLERANCE * len(arm.points)  # the excess is summed over the points
    return after > workspace.arm_excess(arm.positions(previous), arm.points) + tolerance


@dataclass(frozen=True)
class WorkspaceLimit:
    """What `SafeFollower` does at the edge of the workspace (`workspace_limit` in safety.json).

    mode: "slide" sends the nearest target inside the workspace (`WorkspaceSlider`), "hold" keeps the previous target of
        every joint in the action.
    brake: with "slide", how much of the distance between a checked point and a bound one command may take away, at
        `BRAKE_HZ` commands per second: 0.15 is 15 %. So the arm slows down gradually towards the edge. 0 turns it off.
    touch_depth: with "slide", how far (m) the fingertips (`ArmPoint.fingertip`) may go past a bound, e.g. to pick up
        something flat. All other points stop at the bound. 0 turns it off. So put each bound this far before a surface.
    touch_speed: how fast (m/s) the fingertips may move towards the limit in that last part.

    `SafeFollower` only brakes and touches with `brake=True`, as `so101-teleop` and `make_follower` create it.
    """

    mode: str = "slide"
    brake: float = 0.15
    touch_depth: float = 0.01
    touch_speed: float = 0.02

    def __post_init__(self):
        if self.mode not in WORKSPACE_MODES:
            raise ValueError(f"workspace_limit.mode: expected one of {list(WORKSPACE_MODES)}, got {self.mode!r}")
        if not _finite(self.brake) or not 0 <= self.brake < 1:
            raise ValueError(f"workspace_limit.brake: expected a number from 0 up to 1, got {self.brake!r}")
        if not _finite(self.touch_depth) or self.touch_depth < 0:
            raise ValueError(f"workspace_limit.touch_depth: expected a number of metres >= 0, got {self.touch_depth!r}")
        if not _finite(self.touch_speed) or self.touch_speed <= 0:
            raise ValueError(f"workspace_limit.touch_speed: expected a number of m/s > 0, got {self.touch_speed!r}")
        for name in ("brake", "touch_depth", "touch_speed"):
            object.__setattr__(self, name, float(getattr(self, name)))

    @classmethod
    def from_dict(cls, data: Mapping) -> "WorkspaceLimit":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"workspace_limit: unknown keys {unknown}; expected some of {sorted(names)}")
        return cls(**data)


@dataclass(frozen=True)
class SafetyLimits:
    """Soft joint limits and the largest change per command, both in radians, for every joint in `JOINTS`, the
    Cartesian `workspace` the arm must stay in (unbounded by default), and the `rest_pose` {joint: radians} that
    `SafeFollower.disconnect()` moves to before the torque goes off (None: disconnect without moving).
    `workspace_limit` says what happens at the edge of the workspace."""

    joint_limits: dict[str, tuple[float, float]]
    max_step: dict[str, float]
    workspace: Workspace = Workspace()
    rest_pose: dict[str, float] | None = None
    workspace_limit: WorkspaceLimit = WorkspaceLimit()

    def __post_init__(self):
        for name, block in (("joint_limits", self.joint_limits), ("max_step", self.max_step)):
            if set(block) != set(JOINTS):
                missing, unknown = set(JOINTS) - set(block), set(block) - set(JOINTS)
                raise ValueError(f"{name}: missing joints {sorted(missing)}, unknown joints {sorted(unknown)}")
        limits = {}
        for joint, pair in self.joint_limits.items():
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(_finite(v) for v in pair)):
                raise ValueError(f"joint_limits.{joint}: expected [min, max] as two finite numbers, got {pair!r}")
            lower, upper = float(pair[0]), float(pair[1])
            if lower >= upper:
                raise ValueError(f"joint_limits.{joint}: min {lower} must be below max {upper}")
            limits[joint] = (lower, upper)
        steps = {}
        for joint, step in self.max_step.items():
            if not _finite(step) or step <= 0:
                raise ValueError(f"max_step.{joint}: expected a positive finite number, got {step!r}")
            steps[joint] = float(step)
        if not isinstance(self.workspace, Workspace):
            raise TypeError(f"workspace: expected a Workspace, got {type(self.workspace).__name__}")
        object.__setattr__(self, "joint_limits", limits)
        object.__setattr__(self, "max_step", steps)
        if self.rest_pose is not None:
            object.__setattr__(self, "rest_pose", self._checked_rest_pose(self.rest_pose))

    def _checked_rest_pose(self, pose) -> dict[str, float]:
        if not isinstance(pose, Mapping):
            raise TypeError(f"rest_pose: expected {{joint: radians}}, got {pose!r}")
        if set(pose) != set(JOINTS):
            missing, unknown = set(JOINTS) - set(pose), set(pose) - set(JOINTS)
            raise ValueError(f"rest_pose: missing joints {sorted(missing)}, unknown joints {sorted(unknown)}")
        checked = {}
        for joint in JOINTS:
            value = pose[joint]
            if not _finite(value):
                raise ValueError(f"rest_pose.{joint}: expected a finite number, got {value!r}")
            lower, upper = self.joint_limits[joint]
            if not lower <= value <= upper:
                raise ValueError(f"rest_pose.{joint}: {value} is outside joint_limits.{joint} [{lower}, {upper}]")
            checked[joint] = float(value)
        return checked

    @classmethod
    def from_dict(cls, data: dict) -> "SafetyLimits":
        workspace = Workspace.from_dict(data.get("workspace") or {})
        rest_pose = data.get("rest_pose")
        workspace_limit = WorkspaceLimit.from_dict(data.get("workspace_limit") or {})
        return cls(dict(data["joint_limits"]), dict(data["max_step"]), workspace, rest_pose, workspace_limit)

    def with_workspace(self, workspace: Workspace | None) -> "SafetyLimits":
        """These limits with the workspace narrowed to `workspace` as well (`Workspace.tightened`); never widened."""
        return replace(self, workspace=self.workspace.tightened(workspace))

    @classmethod
    def defaults(cls) -> "SafetyLimits":
        """The package defaults (so101/defaults/safety.json). Writes nothing."""
        return cls.from_dict(json.loads(SAFETY_DEFAULTS_PATH.read_text()))

    def outside_urdf_ranges(self, arm: Arm) -> list[str]:
        """The joints whose soft limits reach outside the URDF's joint range in `arm`, as messages."""
        problems = []
        for joint, (lower, upper) in self.joint_limits.items():
            urdf_lower, urdf_upper = arm.joint_ranges[joint]
            if lower < urdf_lower or upper > urdf_upper:
                problems.append(
                    f"joint_limits.{joint} [{lower}, {upper}] reaches outside the range [{urdf_lower}, {urdf_upper}] "
                    f"of {pretty(arm.urdf)}"
                )
        return problems

    @classmethod
    def load(cls, path: Path = SAFETY_CONFIG_PATH, arm: Arm | None = None) -> "SafetyLimits":
        """Your limits file on top of the package defaults; the file is created from the defaults when missing.

        Keys missing from the file are filled from the defaults. `rest_pose` is the exception: it is one pose, so a
        `rest_pose` in your file is used as a whole and must name every joint. The joint limits must lie inside the
        joint ranges of `arm`'s URDF (default: the arm in use, `so101.kinematics.active_arm()`). Invalid limits raise a
        ValueError naming the file.
        """
        if ensure_user_config(path, SAFETY_DEFAULTS_PATH):
            print(f"Created {pretty(path)} from the package defaults.")
        defaults = json.loads(SAFETY_DEFAULTS_PATH.read_text())
        arm = arm if arm is not None else active_arm()
        try:
            user = json.loads(path.read_text())
            merged = merge_defaults(defaults, user)
            if "rest_pose" in user:
                merged["rest_pose"] = user["rest_pose"]
            limits = cls.from_dict(merged)
            problems = limits.outside_urdf_ranges(arm)
            if problems:
                raise ValueError("; ".join(problems))
            return limits
        except (ValueError, TypeError) as e:
            hint = ""
            if str(e).startswith("rest_pose"):
                hint = " Set a rest_pose inside your joint_limits there, or record one with `uv run so101-setup --rest-pose`."
            raise ValueError(f"Invalid safety limits in {pretty(path)}: {e}.{hint}") from e


def _solve_qp(hessian: np.ndarray, gradient: np.ndarray, rows: np.ndarray, room: np.ndarray) -> np.ndarray | None:
    """The step d that minimises ½ dᵀ·hessian·d − gradientᵀ·d with rows·d <= room; None when no step fits.

    Written as a least-distance problem and solved with non-negative least squares (Lawson & Hanson, "Solving Least
    Squares Problems", ch. 23): exact, and fast for a handful of joints.
    """
    lower = np.linalg.cholesky(hessian)
    free = solve_triangular(lower, gradient, lower=True, check_finite=False)
    system = np.vstack(
        [
            -solve_triangular(lower, rows.T, lower=True, check_finite=False),
            rows @ solve_triangular(lower.T, free, check_finite=False) - room,
        ]
    )
    scale = np.linalg.norm(system, axis=0)
    system = system / np.where(scale == 0.0, 1.0, scale)
    target = np.zeros(len(system))
    target[-1] = 1.0
    try:
        weights, distance = nnls(system, target)
    except RuntimeError:  # too many iterations
        return None
    residual = system @ weights - target
    if distance < 1e-9 or -residual[-1] < 1e-12:
        return None
    return solve_triangular(lower.T, free - residual[:-1] / residual[-1], check_finite=False)


@dataclass(frozen=True)
class WorkspaceStatus:
    """What the workspace did to the last command (`SafeFollower.workspace_status`).

    points: every checked point -> "free", "braking" (a bound slows it), "limit" (at a bound) or "touching" (a fingertip
        past a bound). slowed: the bounds that slowed or stopped the arm, such as {"z_min"}.
    bound, point: the bound and the point that limited the command most; None when the workspace didn't change it.
    """

    points: dict[str, str]
    slowed: frozenset[str] = frozenset()
    bound: str | None = None
    point: str | None = None


class WorkspaceSlider:
    """Finds, per command, the allowed target nearest to the requested one, so the arm slides along the workspace edge.

    "Allowed" is inside the workspace, the soft limits and one `max_step` of the previous target. A point that is
    already outside (e.g. at connect) may not go further out. "Nearest" is measured at the gripper tip: its position,
    plus a little orientation (`SLIDE_LEVER`) and joint distance (`SLIDE_JOINT_WEIGHT`). Measured in joint angles, the
    arm sinks to the table when it is pushed against a side limit.

    The search is a few steps of sequential quadratic programming with the exact derivatives of the checked points. It
    starts from the previous target, so the answer changes gradually. It can get stuck behind an obstacle or in a corner:
    when the arm has settled far from the request, one more search starts at the requested pose, and when that ends much
    nearer, the arm goes there (the detour).

    With `brake` (a `WorkspaceLimit.brake`, 0 for none) the workspace is a moving limit: per command, the distance from
    each point to each bound may only shrink by that fraction. Close to a bound the joints are slowed too, all arm
    joints by the same factor, because the servos lag behind a fast target and dip. Moving away is never slowed.

    With `touch_depth` the fingertips may go that far past a bound, at `touch_speed` at most. While the tip moves fast
    along a bound they have to go back to it. Near a bound the gripper closes slowly, and it lifts the arm only when it
    can't close any further without that: lifted jaws would close above a flat object.
    """

    def __init__(
        self,
        limits: "SafetyLimits",
        arm: ArmPoints,
        brake: float = 0.0,
        touch_depth: float = 0.0,
        touch_speed: float = 0.0,
    ):
        self.limits = limits
        self.arm = arm
        self.brake = brake
        self._tip_row = list(arm.names).index("gripper_frame")
        self._touch_depth = np.where(arm.fingertips, touch_depth, 0.0)
        self._touch_speed = np.where(arm.fingertips, touch_speed, 0.0) if touch_depth else np.zeros(len(arm.fingertips))
        self._lower, self._upper = np.array([limits.joint_limits[joint] for joint in JOINTS]).T
        self._step = np.array([limits.max_step[joint] for joint in JOINTS])
        self._bounds = [
            ("xyzr".index(axis), sign, value)
            for axis in "xyzr"
            for side, sign in (("min", -1.0), ("max", 1.0))
            if (value := getattr(limits.workspace, f"{axis}_{side}")) is not None
        ]
        self.reset()

    def reset(self) -> None:
        """Forget the previous answers, e.g. because the arm is not where the last command left it."""
        self._sliding = False
        self._detour: np.ndarray | None = None
        self._detour_tried: np.ndarray | None = None  # the request a detour was searched for
        self._last_request: np.ndarray | None = None  # where the tip was in the last request, and at its start (m)
        self._last_tip: np.ndarray | None = None
        self._along = np.zeros(len(self._bounds))  # the recent speed along each bound (m/s)
        self._held_back: tuple | None = None  # what `limited_points` needs from the last search
        self._reach = 1.0  # the part of a step to search in, less after a search that ran out of time

    def target(
        self,
        previous: Mapping[str, float],
        requested: Mapping[str, float],
        period_s: float = 1 / BRAKE_HZ,
        budget_s: float = SLIDE_BUDGET_S,
    ) -> tuple[dict[str, float], bool] | None:
        """The joint targets to send, and whether the workspace changed them. None when nothing was found in `budget_s`.

        previous: the last target of every joint, by joint name (radians). requested: the joints to move and where to.
        Only those joints move; the result has the same joints. period_s: the time between commands, for the brake.
        """
        deadline = time.perf_counter() + budget_s
        start = np.array([previous[joint] for joint in JOINTS], dtype=float)
        moving = np.array([joint in requested for joint in JOINTS])
        wanted = np.array([requested.get(joint, previous[joint]) for joint in JOINTS], dtype=float)
        request = np.where(moving, np.clip(wanted, self._lower, self._upper), start)
        low = np.clip(self._lower, start - self._step, start + self._step)
        high = np.clip(self._upper, start - self._step, start + self._step)
        direct = np.where(moving, np.clip(request, low, high), start)

        if self._detour_tried is not None and np.abs(request - self._detour_tried)[:-1].max() > DETOUR_MOVED:
            self._detour = self._detour_tried = None
        goal = request
        if self._detour is not None:
            goal = np.append(self._detour[:-1], request[-1])
            direct = np.append(np.clip(goal, low, high)[:-1], direct[-1])

        outside = self._outside(start)
        closing = direct[-1]
        if self.touches:
            direct[-1] = max(closing, start[-1] - self._closing_speed(outside) * period_s)
        depth = self._depth(start, request, period_s)
        edge = np.where(outside > depth, np.maximum(outside + WORKSPACE_TOLERANCE, 0.0), depth)
        closer = (1.0 - self.brake) ** (period_s * BRAKE_HZ) if self.brake else 0.0
        nearer = np.maximum(outside * closer, outside + self._touch_speed * period_s)
        allowed = np.where(outside > depth, edge, np.minimum(nearer, depth))
        back = (outside > depth) & (outside <= self._touch_depth)  # fingertips that must go back to the edge
        returning = np.where(back, np.maximum(depth, outside - TOUCH_RETREAT * period_s), allowed)
        arm_goal = np.append(goal[:-1], start[-1])  # the gripper joint is handled after the arm
        reachable = self._fits(arm_goal, np.where(outside > 0.0, outside + WORKSPACE_TOLERANCE, 0.0))
        # While it slides towards a pose outside the workspace, joint steps towards that pose and the slide back would
        # alternate; so then every target comes from the search.
        passes = reachable or not self._sliding
        if passes and (self.brake or self.touches):
            passes = self._fits(direct, returning)
        if passes and self.brake:
            passes = self._speed_factor(start, direct, outside, period_s) == 1.0
        if passes and not self.leaves(self._named(start), self._named(direct)):
            self._sliding = self._detour is not None
            self._held_back = (direct, direct, outside, returning) if direct[-1] != closing else None
            answer = direct
        else:
            self._sliding = True
            answer = self._slide(start, arm_goal, direct[-1], low, high, moving, returning, reachable, deadline)
            if answer is None and back.any():
                answer = self._slide(start, arm_goal, direct[-1], low, high, moving, allowed, reachable, deadline)
            late = time.perf_counter() > deadline
            self._reach = max(self._reach / 2, SLIDE_REACH_MIN) if late else min(self._reach * 2, 1.0)
            if answer is None:
                return None
            quick = answer
            if self.brake:
                answer = self._slow_down(start, answer, moving, outside, allowed, period_s, deadline)
            self._held_back = (quick, answer, outside, returning)
        self._update_detour(start, answer, request, moving, deadline)
        if self.touches:
            self._last_request = self._tip_position(request)
        changed = self._sliding or self._detour is not None or direct[-1] != closing
        return {joint: float(value) for joint, value in zip(JOINTS, answer, strict=True) if joint in requested}, changed

    @property
    def bounds(self) -> list[str]:
        """The names of the bounds that are set, in the order of the rows of `outside` and `limited_points`."""
        return [bound.name for bound in fields(Workspace) if getattr(self.limits.workspace, bound.name) is not None]

    def outside(self, q: Mapping[str, float]) -> np.ndarray:
        """How far (m) every point's sphere is past every bound (bounds, points), negative inside, at the joints `q`."""
        return self._outside_at(self.arm.position_array(q))

    def limited_points(self) -> np.ndarray:
        """Which points (bounds, points) held the last target back: at their moving limit, or slowing the joints."""
        limited = np.zeros((len(self._bounds), len(self.arm.names)), dtype=bool)
        if self._held_back is None:
            return limited
        quick, answer, before, allowed = self._held_back
        after = self._outside(answer)
        limited |= after >= allowed - 5 * SLIDE_MARGIN
        if not np.array_equal(quick, answer) or not limited.any():  # slowed by the joint speed: by the nearest point
            towards = np.where(after > before, after, -math.inf)
            nearest = np.unravel_index(int(towards.argmax()), towards.shape)
            limited[nearest] |= math.isfinite(towards[nearest])
        return limited

    @property
    def touches(self) -> bool:
        """Whether the fingertips may go past a bound."""
        return bool(self._touch_depth.any())

    def leaves(self, previous: Mapping[str, float], requested: Mapping[str, float]) -> bool:
        """`leaves_workspace`, except that the fingertips may be up to `touch_depth` past a bound."""
        if not self.touches:
            return leaves_workspace(previous, requested, self.limits.workspace, self.arm)
        before, after = (self._outside_at(self.arm.position_array(q)) for q in (previous, requested))
        return bool((after > np.maximum(before, self._touch_depth) + WORKSPACE_TOLERANCE).any())

    def _tip_position(self, x: np.ndarray) -> np.ndarray:
        return self.arm.position_array(self._named(x))[self._tip_row]

    def _closing_speed(self, outside: np.ndarray) -> float:
        """How fast the gripper may close (rad/s): slowly when a fingertip is near a bound."""
        left = max(0.0, -float(outside[:, self.arm.fingertips].max()))
        return BRAKE_JOINT_SPEED + BRAKE_JOINT_GAIN * left

    def _depth(self, start: np.ndarray, request: np.ndarray, period_s: float) -> np.ndarray:
        """How far every point may be past every bound now (bounds, points): the fingertips less when they move fast."""
        if not self.touches:
            return np.zeros((len(self._bounds), len(self._touch_depth)))
        if self._last_request is not None:
            tip = self._tip_position(start)
            moves = np.array([self._tip_position(request) - self._last_request, tip - self._last_tip])
            speeds = [np.linalg.norm(moves - np.outer(moves @ n, n), axis=1).max() for n in self._normals(tip)]
            self._along = np.maximum(self._along * math.exp(-period_s / TOUCH_CALM), np.array(speeds) / period_s)
        self._last_tip = self._tip_position(start)
        share = np.clip((TOUCH_FAST - self._along) / (TOUCH_FAST - TOUCH_SLOW), 0.0, 1.0)
        return share[:, None] * self._touch_depth

    def _normals(self, tip: np.ndarray) -> list[np.ndarray]:
        """The direction straight across each bound, at the gripper tip."""
        radial = np.array([tip[0], tip[1], 0.0]) / max(math.hypot(tip[0], tip[1]), 1e-9)
        return [np.append(np.eye(3), [radial], axis=0)[axis] for axis, _, _ in self._bounds]

    def _speed_factor(self, start, answer, outside, period_s) -> float:
        """How much the arm joints must slow down between `start` and `answer`, close to a bound: 1 is not at all."""
        before, position = (self.arm.position_array(self._named(x)) for x in (start, answer))
        after = self._outside_at(position)
        approaching = after > outside - BRAKE_AWAY * np.linalg.norm(position - before, axis=1)
        if not approaching.any():
            return 1.0
        left = max(0.0, -float(np.maximum(outside, after)[approaching].max()))
        speed = float(np.abs(answer - start)[:-1].max()) / period_s
        return min(1.0, (BRAKE_JOINT_SPEED + BRAKE_JOINT_GAIN * left) / max(speed, 1e-9))

    def _slow_down(self, start, answer, moving, outside, allowed, period_s, deadline) -> np.ndarray:
        """`answer`, or a point on the way there when it is too fast: every arm joint slowed by the same factor."""
        factor = self._speed_factor(start, answer, outside, period_s)
        if factor == 1.0:
            return answer
        slower = np.append((start + factor * (answer - start))[:-1], answer[-1])
        if self._fits(slower, allowed):
            return slower
        # The straight line in joint angles can cut a corner of the moving limit: take the nearest target that doesn't.
        joints = moving.copy()
        joints[-1] = False
        largest = np.abs(slower - start)[:-1].max()
        low, high = start - largest, start + largest
        for gripper in (answer[-1], start[-1]):
            begin = np.append(start[:-1], gripper)
            found = self._search(begin, self._tip(slower), slower, low, high, joints, allowed, deadline)[0]
            if found is not None:
                return found
        return start

    def _slide(self, start, goal, gripper, low, high, moving, allowed, reachable, deadline) -> np.ndarray | None:
        arm_joints = moving.copy()
        arm_joints[-1] = False
        # A pose the arm can have is approached in joint angles, which gets there whenever nothing is in between.
        # Otherwise the tip gets as near as it can.
        pose = None if reachable else self._tip(goal)
        # A smaller step takes less searching: on a slow computer the arm moves slower instead of standing still.
        inside = np.clip(start, low, high)
        low, high = inside + self._reach * (low - inside), inside + self._reach * (high - inside)
        answer = self._search(start, pose, goal, low, high, arm_joints, allowed, deadline)[0]
        if answer is None or gripper == start[-1]:
            return answer
        with_gripper = np.append(answer[:-1], gripper)
        if self._fits(with_gripper, allowed):
            return with_gripper
        if self.touches:  # closing slowly goes before lifting: lifted jaws close above a flat object
            fits = self._gripper_that_fits(with_gripper, start[-1], gripper, allowed)
            if gripper > start[-1] or fits < start[-1] - TOUCH_CLOSED:
                return np.append(answer[:-1], fits)
        if gripper < start[-1]:  # closing may move the arm, e.g. up when the jaw swings down; opening may not
            lifted = self._search(with_gripper, pose, goal, low, high, arm_joints, allowed, deadline)[0]
            if lifted is not None:
                return lifted
        return np.append(answer[:-1], self._gripper_that_fits(with_gripper, start[-1], gripper, allowed))

    def _gripper_that_fits(self, x: np.ndarray, fits: float, does_not: float, allowed) -> float:
        """The gripper joint nearest to `does_not` that is allowed, coming from `fits`, with the arm at `x`."""
        x = x.copy()
        for _ in range(GRIPPER_BISECTIONS):
            x[-1] = (fits + does_not) / 2
            if self._fits(x, allowed):
                fits = x[-1]
            else:
                does_not = x[-1]
        return fits

    def _update_detour(self, start, answer, request, moving, deadline) -> None:
        """Start a detour when the arm has settled far from the request, and end it when the arm has settled there."""
        if not self._sliding or np.abs(answer - start).max() > SETTLED:
            return
        if self._detour is not None:
            self._detour = None  # arrived, or stuck on the way
            return
        if self._detour_tried is not None:
            return
        goal = np.append(request[:-1], answer[-1])
        pose = self._tip(goal)
        distance = self._distance(self._tip(answer), pose, answer, goal)
        if distance < DETOUR_DISTANCE**2:
            return
        self._detour_tried = request.copy()
        joints = moving.copy()
        joints[-1] = False
        found, left = self._search(goal, pose, goal, self._lower, self._upper, joints, 0.0, deadline)
        if found is not None and left < DETOUR_GAIN**2 * distance:
            self._detour = found

    def _search(self, start, pose, goal, low, high, joints, allowed, deadline) -> tuple[np.ndarray | None, float]:
        """The allowed joint positions nearest to `goal`, searched from `start`, and their squared distance.

        pose: the tip pose of `goal` to get near to; None to measure the distance in joint angles. Only `joints` move.
        (None, inf) when no allowed position was found before the `deadline`.
        """
        best, least = None, math.inf
        free = np.flatnonzero(joints)
        if not len(free):
            return (start, 0.0) if self._fits(start, allowed) else (None, math.inf)
        identity = np.eye(len(free))
        x = start
        for _ in range(SLIDE_ITERATIONS):
            positions, derivatives, tip, tip_derivatives = self.arm.tip_jacobian(self._named(x), SLIDE_LEVER)
            outside = self._outside_at(positions)
            distance = self._distance(tip, pose, x, goal)
            if (outside <= allowed).all():
                converged = distance >= least * (1 - 1e-3) - 1e-10
                if distance < least:
                    best, least = x, distance
                if converged:
                    break
            if time.perf_counter() > deadline:
                break
            if pose is None:
                hessian, gradient = identity, (goal - x)[free]
            else:
                moves = tip_derivatives[:, free]
                hessian = moves.T @ moves + SLIDE_JOINT_WEIGHT**2 * identity
                gradient = moves.T @ (pose - tip) + SLIDE_JOINT_WEIGHT**2 * (goal - x)[free]
            room = allowed - outside
            near = room < SLIDE_NEAR
            rows = np.vstack([self._outside_derivatives(positions, derivatives)[near][:, free], identity, -identity])
            limits = np.concatenate([room[near] - SLIDE_MARGIN, (high - x)[free], (x - low)[free]])
            step = _solve_qp(hessian, gradient, rows, limits)
            if step is None or (best is not None and np.abs(step).max() < 1e-5):
                break
            x = x.copy()
            x[free] = np.clip(x[free] + step, low[free], high[free])
        return best, least

    @staticmethod
    def _named(x: np.ndarray) -> dict[str, float]:
        return dict(zip(JOINTS, x.tolist(), strict=True))

    def _tip(self, x: np.ndarray) -> np.ndarray:
        return self.arm.tip_jacobian(self._named(x), SLIDE_LEVER)[2]

    @staticmethod
    def _distance(tip, pose, x, goal) -> float:
        """The squared distance `_search` minimises: in metres at the tip, or in radians without a `pose`."""
        joints = float(((x - goal) ** 2).sum())
        return joints if pose is None else float(((tip - pose) ** 2).sum()) + SLIDE_JOINT_WEIGHT**2 * joints

    def _fits(self, x: np.ndarray, allowed) -> bool:
        return bool((self._outside(x) <= allowed).all())

    def _outside(self, x: np.ndarray) -> np.ndarray:
        return self._outside_at(self.arm.position_array(self._named(x)))

    def _outside_at(self, positions: np.ndarray) -> np.ndarray:
        """How far every point's sphere is past every bound (bounds, points); negative inside."""
        x, y, z = positions.T
        along = (x, y, z, np.hypot(x, y))
        return np.array([sign * (along[axis] - value) + self.arm.radii for axis, sign, value in self._bounds])

    def _outside_derivatives(self, positions: np.ndarray, derivatives: np.ndarray) -> np.ndarray:
        """The derivatives of `_outside_at` per joint (bounds, points, joints)."""
        r = np.maximum(np.hypot(positions[:, 0], positions[:, 1]), 1e-9)[:, None]
        radial = (positions[:, 0, None] * derivatives[:, 0] + positions[:, 1, None] * derivatives[:, 1]) / r
        along = (derivatives[:, 0], derivatives[:, 1], derivatives[:, 2], radial)
        return np.array([sign * along[axis] for axis, sign, _ in self._bounds])


def save_rest_pose(pose: Mapping[str, float], path: Path = SAFETY_CONFIG_PATH) -> tuple[dict[str, float], list[str]]:
    """Store `pose` ({joint: radians}, e.g. measured on the real arm) as `rest_pose` in the safety file `path`.

    A joint outside the file's `joint_limits` (a folded arm often rests on a mechanical stop, beyond the soft limits)
    is stored `REST_MARGIN` inside them. Returns the stored pose and the joints that had to be moved inwards. The file
    is created from the package defaults when missing; its other settings are kept.
    """
    limits = SafetyLimits.load(path)
    stored, moved = {}, []
    for joint in JOINTS:
        value = float(pose[joint])
        if not math.isfinite(value):
            raise ValueError(f"rest_pose.{joint}: expected a finite number, got {value!r}")
        value = round(value, 3)
        lower, upper = limits.joint_limits[joint]
        if not lower <= value <= upper:
            value = round(min(max(value, lower + REST_MARGIN), upper - REST_MARGIN), 3)
            moved.append(joint)
        stored[joint] = value
    data = json.loads(path.read_text())
    data["rest_pose"] = stored
    replace(limits, rest_pose=stored)  # validates before anything is written
    path.write_text(json.dumps(data, indent=4) + "\n")
    return stored, moved


class SafeFollower:
    """A `Follower` that validates, clamps and step-limits every action before forwarding it to `robot`.

    robot: any `so101.robot.Follower` (`RealFollower`, `MujocoFollower`), in model radians.
    limits: the soft limits; None loads so101_config/safety.json (created from the defaults when missing).
    workspace: a task's own workspace. It narrows `limits.workspace` (`Workspace.tightened`), never widens it;
        `self.limits.workspace` is the one in use.
    brake: slow down near the edge of the workspace (`limits.workspace_limit.brake`) and let the fingertips go slowly
        past it (`touch_depth`, `touch_speed`). Off by default, so a policy trained without it behaves the same;
        `so101-teleop` and `make_follower` turn it on.
    control_hz: how often you call `send_action`, for the brake. Defaults to the sim's own rate, or 30.

    `last_clipped` maps `"<joint>.pos"` -> (requested, sent) for the joints the last command changed. `last_held` is
    True when the workspace changed the last command: the arm slid along its edge, or was held there.

    `workspace_status()` tells which bound and which point did that.

    `disconnect()` moves the arm to `limits.rest_pose` first (`rest()`); `disconnect(rest=False)` skips that.
    """

    def __init__(
        self,
        robot,
        limits: SafetyLimits | None = None,
        workspace: Workspace | None = None,
        brake: bool = False,
        control_hz: float | None = None,
    ):
        self.robot = robot
        limits = limits if limits is not None else SafetyLimits.load()
        self.limits = limits.with_workspace(workspace)
        self.last_clipped: dict[str, tuple[float, float]] = {}
        self.last_held = False
        self._arm = ArmPoints()
        limit = self.limits.workspace_limit
        touch = brake and limit.mode == "slide"
        self._slider = WorkspaceSlider(
            self.limits,
            self._arm,
            limit.brake if brake else 0.0,
            limit.touch_depth if touch else 0.0,
            limit.touch_speed,
        )
        # The sim advances by its own period per command, whatever the caller's pace.
        self._sim_hz = getattr(robot, "control_hz", None)
        self.control_hz = float(control_hz or self._sim_hz or BRAKE_HZ)
        self._goal: dict[str, float] | None = None  # joint -> last target sent (radians)
        self._stopped: dict[str, float] | None = None  # the target that was held back as a whole, not slid
        self._last_warning = -math.inf

    @property
    def observation_features(self) -> dict[str, Any]:
        return self.robot.observation_features

    @property
    def action_features(self) -> dict[str, Any]:
        return self.robot.action_features

    @property
    def is_connected(self) -> bool:
        return self.robot.is_connected

    def connect(self) -> None:
        """Connect the robot and take its current position as the first goal, so the first step starts from there."""
        self.robot.connect()
        obs = self.robot.get_observation()
        self._goal = {joint: float(obs[f"{joint}{SUFFIX}"]) for joint in JOINTS}
        self._slider.reset()
        self.last_clipped = {}
        self.last_held = False

    def disconnect(self, rest: bool = True) -> None:
        """Move to the rest pose (`rest()`, unless `rest=False`), then disconnect the robot, which turns torque off.

        The robot is disconnected even when the move fails (e.g. the bus itself failed): the error is logged.
        """
        try:
            if rest and self._goal is not None:
                try:
                    self.rest()
                except Exception as e:  # noqa: BLE001 - disconnecting matters more than the reason
                    log.error("Could not move to the rest pose (%s: %s); disconnecting anyway.", type(e).__name__, e)
        finally:
            self._goal = None
            self.robot.disconnect()

    def rest(self, timeout_s: float = 5.0, tolerance: float = 0.05, hz: float | None = None) -> bool:
        """Move to `limits.rest_pose`, a pose where the arm can stay with torque off. Returns True when it got there.

        Sends the rest pose through the same clamp, step limit and workspace limit as `send_action`, `hz` times per
        second (default `REST_HZ`), until every observed joint is within `tolerance` (rad) of it. After `timeout_s` it
        stops and logs a warning. Without a rest pose (`limits.rest_pose` is None) it does nothing and returns False.
        """
        if self._goal is None:
            raise RuntimeError("SafeFollower is not connected; call connect() first.")
        pose = self.limits.rest_pose
        if pose is None:
            log.info("No rest_pose in the safety limits; not moving before torque off.")
            return False
        period = 1.0 / (hz or REST_HZ)
        action = {f"{joint}{SUFFIX}": value for joint, value in pose.items()}
        deadline = time.monotonic() + timeout_s
        while True:
            start = time.monotonic()
            obs = self.robot.get_observation()
            errors = {joint: abs(float(obs[f"{joint}{SUFFIX}"]) - value) for joint, value in pose.items()}
            off = {joint: error for joint, error in errors.items() if error > tolerance}
            if not off:
                return True
            if start >= deadline:
                details = ", ".join(f"{joint} {error:.3f}" for joint, error in off.items())
                reason = " (at the edge of the workspace)" if self.last_held else ""
                log.warning("Did not reach the rest pose within %.1f s%s; off by (rad): %s", timeout_s, reason, details)
                return False
            self._send(action, self._sim_hz or 1.0 / period)
            time.sleep(max(period - (time.monotonic() - start), 0.0))

    def get_observation(self) -> dict[str, Any]:
        return self.robot.get_observation()

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Validate, clamp to the soft limits, limit the step, stay inside the workspace, then forward.

        Returns what the robot actually sent. When the move would take the arm out of the workspace (`leaves_workspace`),
        the joints in this action go to the nearest targets inside it (`WorkspaceSlider`). With `workspace_limit.mode`
        "hold", or when the search finds nothing in time, they keep their previous targets.
        Raises UnsafeActionError (and sends nothing) for an unknown key or a value that is not a finite number.
        """
        sent = self._send(action)
        self._warn_if_clipped()
        return sent

    def _send(self, action: dict[str, float], hz: float | None = None) -> dict[str, float]:
        """`send_action` without the warning: `rest()` is limited on every step by design."""
        if self._goal is None:
            raise RuntimeError("SafeFollower is not connected; call connect() first.")
        requested = self._validate(action)

        targets, self.last_held = self._limit(requested, 1.0 / (hz or self.control_hz))
        safe = {f"{joint}{SUFFIX}": value for joint, value in targets.items()}
        sent = self.robot.send_action(safe)
        if any(key in sent and not math.isclose(sent[key], value, abs_tol=1e-9) for key, value in safe.items()):
            self._slider.reset()  # the robot changed the command: the arm isn't where the search left it

        self.last_clipped = {}
        for key, value in sent.items():
            joint = key.removesuffix(SUFFIX)
            if joint in self._goal:
                self._goal[joint] = float(value)
            if joint in requested and not math.isclose(value, requested[joint], abs_tol=1e-9):
                self.last_clipped[key] = (requested[joint], float(value))
        return sent

    @property
    def brakes(self) -> bool:
        """Whether it slows down near the edge of the workspace, or lets the fingertips touch past it (`brake=True`)."""
        return self._slider.brake > 0 or self._slider.touches

    def workspace_status(self) -> WorkspaceStatus:
        """Which bound and which point limited the last command, and the state of every checked point at its target."""
        slider, names = self._slider, self._arm.names
        if self._goal is None or not self.limits.workspace.bounded:
            return WorkspaceStatus(dict.fromkeys(names, "free"))
        outside = slider.outside(self._goal)
        if not self.last_held:
            limited = np.zeros(outside.shape, dtype=bool)
        elif self._stopped is not None:
            limited = slider.outside(self._stopped) > np.maximum(outside, 0.0) + WORKSPACE_TOLERANCE
        else:
            limited = slider.limited_points()
        nearest = outside.max(axis=0)
        states = np.full(len(names), "free", dtype=object)
        states[limited.any(axis=0)] = "braking"
        states[nearest >= -AT_LIMIT] = "limit"
        if slider.touches:
            states[self._arm.fingertips & (nearest > AT_LIMIT)] = "touching"
        points = dict(zip(names, states.tolist(), strict=True))
        if not limited.any():
            return WorkspaceStatus(points)
        bounds = slider.bounds
        slowed = frozenset(bounds[i] for i in np.flatnonzero(limited.any(axis=1)))
        bound, point = np.unravel_index(int(np.where(limited, outside, -math.inf).argmax()), outside.shape)
        return WorkspaceStatus(points, slowed, bounds[bound], names[point])

    def _limit(self, requested: dict[str, float], period_s: float) -> tuple[dict[str, float], bool]:
        """The targets to send for `requested` {joint: radians}, and whether the workspace changed them."""
        self._stopped = None
        targets = {}
        for joint, value in requested.items():
            lower, upper = self.limits.joint_limits[joint]
            step = self.limits.max_step[joint]
            prev = self._goal[joint]
            clamped = min(max(value, lower), upper)
            targets[joint] = prev + min(max(clamped - prev, -step), step)
        if not targets or not self.limits.workspace.bounded:
            return targets, False
        if self.limits.workspace_limit.mode == "slide":
            found = self._slider.target(self._goal, requested, period_s)
            if found is not None and not found[1]:
                return targets, False
            if found is not None and not self._slider.leaves(self._goal, self._goal | found[0]):
                return found
            self._slider.reset()
        if self._leaves(targets):
            self._stopped = self._goal | targets
            return {joint: self._goal[joint] for joint in targets}, True
        return targets, False

    def _leaves(self, targets: Mapping[str, float]) -> bool:
        return leaves_workspace(self._goal, self._goal | dict(targets), self.limits.workspace, self._arm)

    def _validate(self, action: dict) -> dict[str, float]:
        """The action as {joint: radians}, or UnsafeActionError for the first bad entry."""
        if not isinstance(action, dict):
            raise UnsafeActionError(f"Action must be a dict, got {type(action).__name__}.")
        requested = {}
        for key, value in action.items():
            joint = key.removesuffix(SUFFIX) if isinstance(key, str) else None
            if not isinstance(key, str) or not key.endswith(SUFFIX) or joint not in JOINTS:
                raise UnsafeActionError(f"Unknown action key {key!r}; expected one of {[j + SUFFIX for j in JOINTS]}.")
            if not _finite(value):
                raise UnsafeActionError(f"{key} must be a finite number, got {value!r}.")
            requested[joint] = float(value)
        return requested

    def _warn_if_clipped(self) -> None:
        if not self.last_clipped:
            return
        now = time.monotonic()
        if now - self._last_warning < WARN_INTERVAL_S:
            return
        self._last_warning = now
        details = ", ".join(f"{key} {req:.3f} -> {sent:.3f}" for key, (req, sent) in self.last_clipped.items())
        reason = " (at the edge of the workspace)" if self.last_held else ""
        log.warning("SafeFollower limited the action%s (rad): %s", reason, details)

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        if self.is_connected:
            self.disconnect()
