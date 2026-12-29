"""Measure how high the table is, by lowering the closed gripper onto it at a few spots.

The slow touch at the edge of the workspace (`WorkspaceLimit.touch_depth`) is only as gentle as `z_min` is accurate. The
model has the table at z = 0, but the bottom of the base and the calibration are some millimetres off on a real arm.

`measure_table` lowers the gripper at `SPEED`. While it moves freely the arm follows its target at a constant distance;
on the table it stays behind. So this needs only the joint positions, which is all the real arm's driver reads.
`uv run so101-measure-table` runs it and stores the result (see docs/safety.md).
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints
from so101.robot import Follower
from so101.safety import SafeFollower, SafetyLimits
from so101.utils.paths import SAFETY_CONFIG_PATH, pretty

SUFFIX = ".pos"
HOVER = 0.05  # m above the expected table: where the gripper starts to go down
TRAVEL = 0.03  # m above the expected table: the lowest the arm may be between the spots
DEEPEST = 0.03  # m below the expected table: there is no table when the gripper gets here
SPEED = 0.01  # m/s down
BEHIND = 0.003  # m: this much further behind its target than while moving freely means that the gripper is on the table
CONSECUTIVE = 3  # observations in a row
FREE_START_S, FREE_END_S = 0.5, 1.0  # after the start of the way down: when the free distance is measured
TRAVEL_SPEED = 1.0  # rad/s per joint between the spots
ARRIVED = 0.03  # rad
GRIPPER = 0.0  # rad: closed
MAX_TILT = 0.4  # rad: how far the gripper may tilt from pointing straight down, to reach the far spots
# Where to measure: the distance from the shoulder_pan axis (m) and the angle around it (rad).
REACHES = (0.18, 0.24, 0.30)
ANGLES = (-0.5, 0.0, 0.5)
UNEVEN = 0.004  # m between the lowest and the highest spot: more points to a calibration error or a tilted table
DEFAULT_MARGIN = 0.01  # m above the table for z_min when the fingertips may not go past it (touch_depth = 0)

log = logging.getLogger(__name__)


class TableNotFoundError(RuntimeError):
    """The gripper met nothing, or something far too early."""


@dataclass(frozen=True)
class Spot:
    """One measurement. height: metres in the base frame, None when nothing was found down to `DEEPEST`."""

    x: float
    y: float
    height: float | None


def measure_table(
    robot: Follower,
    limits: SafetyLimits | None = None,
    *,
    expected: float = 0.0,
    hz: float = 30.0,
    pace: bool = True,
    report: Callable[[Spot], None] = lambda spot: None,
) -> list[Spot]:
    """Lower the gripper of `robot` (not connected, without `SafeFollower`) at every spot and return what it found.

    The joint limits, the step limit and every bound of the workspace except `z_min` apply. The lowest point never goes
    more than `DEEPEST` below `expected`, the height (m) where the table should be. Ends in the rest pose, disconnected,
    also after an error. pace: wait between commands; False only for a sim that nobody watches.

    Raises `TableNotFoundError` when no spot has a table, or something is in the way at the start of the way down.
    """
    limits = limits if limits is not None else SafetyLimits.load()
    arm = ArmPoints()
    above, below = (
        replace(
            limits,
            workspace=replace(limits.workspace, z_min=z_min),
            workspace_limit=replace(limits.workspace_limit, touch_depth=0.0),
            max_step={joint: min(step, TRAVEL_SPEED / hz) for joint, step in limits.max_step.items()},
        )
        for z_min in (expected + TRAVEL, expected - DEEPEST)
    )
    paths = [path for path in _paths(arm, limits, above, below, expected) if path is not None]
    if not paths:
        raise TableNotFoundError("No spot can be reached inside the joint limits and the workspace.")

    travel, probe = SafeFollower(robot, above, brake=True, control_hz=hz), SafeFollower(robot, below, control_hz=hz)
    clock = _Clock(hz if pace else None)
    spots = []
    travel.connect()
    try:
        for path in paths:
            _go(travel, path.joints(HOVER), clock, hz)
            # `probe` drives the same arm with a lower limit: it takes over the last target, and gives it back.
            probe._goal = dict(travel._goal)
            probe._slider.reset()
            try:
                height = _lower(probe, path, arm, clock, hz)
                _raise(probe, path, arm, clock, hz)
            finally:
                travel._goal = dict(probe._goal)
                travel._slider.reset()
            spots.append(Spot(path.x, path.y, None if height is None else expected + height))
            report(spots[-1])
    finally:
        travel.disconnect()
    if all(spot.height is None for spot in spots):
        raise TableNotFoundError(f"No table down to {(expected - DEEPEST) * 100:.0f} cm at any of {len(spots)} spots.")
    return spots


def table_height(spots: Sequence[Spot]) -> float:
    """The height of the highest spot (m), so that the arm presses into the table nowhere."""
    return max(spot.height for spot in spots if spot.height is not None)


def unevenness(spots: Sequence[Spot]) -> float:
    """The difference (m) between the highest and the lowest spot."""
    return table_height(spots) - min(spot.height for spot in spots if spot.height is not None)


def recommended_z_min(height: float, limits: SafetyLimits) -> float:
    """`workspace.z_min` for a table at `height`: `touch_depth` above it, because the fingertips may go that far past it."""
    return round(height + (limits.workspace_limit.touch_depth or DEFAULT_MARGIN), 4)


def save_z_min(z_min: float, path: Path = SAFETY_CONFIG_PATH) -> None:
    """Store `z_min` in the safety file `path`; its other settings are kept."""
    limits = SafetyLimits.load(path)  # creates the file when missing
    replace(limits, workspace=replace(limits.workspace, z_min=z_min))  # validates before anything is written
    data = json.loads(path.read_text())
    data.setdefault("workspace", {})["z_min"] = z_min
    path.write_text(json.dumps(data, indent=4) + "\n")
    log.info("Stored z_min = %.4f in %s.", z_min, pretty(path))


class _Clock:
    """Keeps the pace of the commands; None doesn't wait."""

    def __init__(self, hz: float | None):
        self._period = 1.0 / hz if hz else 0.0
        self._next = time.monotonic()

    def tick(self) -> None:
        if self._period:
            time.sleep(max(self._next - time.monotonic(), 0.0))
            self._next = max(self._next + self._period, time.monotonic())


class _Path:
    """Straight down at one spot. Heights are those of the arm's lowest checked point, above the expected table."""

    def __init__(self, x: float, y: float, heights: np.ndarray, poses: np.ndarray):
        self.x, self.y = x, y
        order = np.argsort(heights)
        self._heights, self._poses = heights[order], poses[order]

    def joints(self, height: float) -> dict[str, float]:
        return {
            joint: float(np.interp(height, self._heights, values))
            for joint, values in zip(JOINTS, self._poses.T, strict=True)
        }


def _lowest(arm: ArmPoints, q: dict[str, float]) -> float:
    return float((arm.position_array(q)[:, 2] - arm.radii).min())


def _paths(arm: ArmPoints, limits: SafetyLimits, above: SafetyLimits, below: SafetyLimits, expected: float):
    """A `_Path` per spot, None for the spots that the arm can't reach inside its limits."""
    lower, upper = np.array([limits.joint_limits[joint] for joint in JOINTS]).T
    gripper = float(np.clip(GRIPPER, lower[-1], upper[-1]))
    pan = arm.link_frames(dict.fromkeys(JOINTS, 0.0))["shoulder_link"][:3, 3]

    for reach in REACHES:
        for angle in ANGLES:
            x, y = pan[0] + reach * np.cos(angle), pan[1] + reach * np.sin(angle)
            q = np.clip(np.array([-angle, 0.2, -0.1, 1.4, 0.0]), lower[:-1], upper[:-1])
            poses, heights, fits = [], [], True
            for z in np.arange(HOVER + 0.01, -DEEPEST - 0.021, -0.005):

                def error(joints, x=x, y=y, z=z):
                    frame = arm.link_frames(dict(zip(JOINTS, [*joints, gripper], strict=True)))["gripper_frame_link"]
                    away = [*(frame[:2, 3] - (x, y)), frame[2, 3] - (expected + z)]
                    return np.concatenate([np.multiply(away, 50), frame[:3, 2] + (0, 0, 1), [joints[4]]])

                found = least_squares(error, q, bounds=(lower[:-1], upper[:-1]), max_nfev=50)
                q = np.clip(found.x, lower[:-1] + 1e-9, upper[:-1] - 1e-9)
                fits &= bool(np.abs(found.fun[:3]).max() < 0.1 and np.linalg.norm(found.fun[3:5]) < MAX_TILT)  # 0.1: 2 mm
                pose = np.append(q, gripper)
                named = dict(zip(JOINTS, pose.tolist(), strict=True))
                height = _lowest(arm, named) - expected
                bounds = above if height >= TRAVEL else below
                if height >= -DEEPEST:
                    fits &= bounds.workspace.arm_excess(arm.positions(named), arm.points) == 0.0
                poses.append(pose)
                heights.append(height)
            reaches = max(heights) >= HOVER and min(heights) <= -DEEPEST
            yield _Path(x, y, np.array(heights), np.array(poses)) if fits and reaches else None


def _action(pose: dict[str, float]) -> dict[str, float]:
    return {f"{joint}{SUFFIX}": value for joint, value in pose.items()}


def _observe(robot: SafeFollower) -> dict[str, float]:
    obs = robot.get_observation()
    return {joint: float(obs[f"{joint}{SUFFIX}"]) for joint in JOINTS}


def _go(robot: SafeFollower, pose: dict[str, float], clock: _Clock, hz: float, timeout_s: float = 10.0) -> None:
    """Move to `pose` and wait until the arm stands still there."""
    still = 0
    before = _observe(robot)
    for _ in range(int(timeout_s * hz)):
        robot._send(_action(pose))
        clock.tick()
        now = _observe(robot)
        near = all(abs(now[joint] - pose[joint]) < ARRIVED for joint in JOINTS)
        slow = all(abs(now[joint] - before[joint]) < 1e-3 for joint in JOINTS)
        still = still + 1 if near and slow else 0
        if still >= hz / 5:
            return
        before = now
    raise TableNotFoundError("The arm did not reach the place above a spot: something is in the way, or a limit.")


def _lower(robot: SafeFollower, path: _Path, arm: ArmPoints, clock: _Clock, hz: float) -> float | None:
    """Go down until the arm stays behind its target. The height above the expected table, None when it met nothing."""
    expected = robot.limits.workspace.z_min + DEEPEST
    free, behind = [], 0
    steps = int((HOVER + DEEPEST) / SPEED * hz)
    for i in range(1, steps + 1):
        target = path.joints(HOVER - i * SPEED / hz)
        robot._send(_action(target))
        clock.tick()
        height = _lowest(arm, _observe(robot))
        lag = height - _lowest(arm, target)
        seconds = i / hz
        if seconds < FREE_START_S:
            continue
        if seconds < FREE_END_S:
            free.append(lag)
            if max(free) - min(free) > BEHIND:
                raise TableNotFoundError(
                    f"The gripper met something more than {(HOVER - FREE_END_S * SPEED) * 100:.0f} cm above the "
                    "expected table. Clear the table, or check the calibration."
                )
            continue
        behind = behind + 1 if lag > float(np.median(free)) + BEHIND else 0
        if behind >= CONSECUTIVE:
            return height - expected
    return None


def _raise(robot: SafeFollower, path: _Path, arm: ArmPoints, clock: _Clock, hz: float) -> None:
    """Back up along the same line, a bit faster than down."""
    expected = robot.limits.workspace.z_min + DEEPEST
    for height in np.arange(_lowest(arm, robot._goal) - expected, HOVER, 5 * SPEED / hz):
        robot._send(_action(path.joints(float(height))))
        clock.tick()
