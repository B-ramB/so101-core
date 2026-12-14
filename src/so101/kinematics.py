"""Forward kinematics of the SO-101 follower for the safety checks: numpy + yourdfpy, no mujoco.

`ArmPoints().positions(q)` returns, in the base frame (base_link at the origin, x forward, z up, metres), a few points
of the arm that can hit the table: the elbow and wrist joints, the gripper frame and the two jaw tips. `q` is in model
radians, keyed by joint name or `"<joint>.pos"`, so an observation or an action works directly.

Each point has a clearance `radius`: the elbow and wrist points sit on the joint axes, and the servo housings around
them stick out by about that much. `so101.safety.Workspace` keeps every point's sphere inside the workspace.

Where the numbers come from (so101/defaults/, shipped with the package, so the safety layer needs no downloaded file):
- the joint origins: `so101.urdf`, a copy of the fetched follower URDF `so101_new_calib.urdf` (the same file the
  MuJoCo model is generated from) without meshes, parsed with yourdfpy;
- the points, their links, offsets and radii: `kinematics.json` (its `_help` says how each was established).
tests/test_sim_kinematics.py checks all of it against the MuJoCo model built from the fetched URDF and its meshes.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yourdfpy

from so101.conventions import JOINTS
from so101.utils.paths import KINEMATICS_DEFAULTS_PATH

SUFFIX = ".pos"
BASE_LINK = "base_link"
# The fixed joint that places the URDF's gripper-tip frame (gripper_frame_link) on gripper_link.
GRIPPER_FRAME_JOINT = "gripper_frame_joint"


@dataclass(frozen=True)
class ArmPoint:
    """A point on the arm: `offset` in the frame of `link`, with a clearance `radius` (metres)."""

    link: str
    offset: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class Arm:
    """The kinematic chain and the checked points, as `load_arm` reads them.

    `chain` lists (joint, parent link, child link, origin) from the base out, in `JOINTS` order, followed by the fixed
    gripper-frame joint (joint None). `origin` is the URDF <origin> as a 4x4 transform; every movable joint turns about
    its own z axis.
    """

    chain: tuple[tuple[str | None, str, str, np.ndarray], ...]
    points: dict[str, ArmPoint]


def load_arm(path: Path = KINEMATICS_DEFAULTS_PATH) -> Arm:
    """Read `kinematics.json` at `path` and the URDF it names (relative to it). ValueError when either does not fit."""
    data = json.loads(path.read_text())
    urdf = yourdfpy.URDF.load(
        path.parent / data["urdf"],
        build_scene_graph=False,
        build_collision_scene_graph=False,
        load_meshes=False,
        load_collision_meshes=False,
    )
    joints = {joint.name: joint for joint in urdf.robot.joints}
    links = {BASE_LINK}
    chain = []
    for name in (*JOINTS, GRIPPER_FRAME_JOINT):
        joint = joints.get(name)
        if joint is None:
            raise ValueError(f"{data['urdf']}: no joint {name!r}")
        expected = "fixed" if name == GRIPPER_FRAME_JOINT else "revolute"
        if joint.type != expected:
            raise ValueError(f"{data['urdf']}: joint {name!r} is {joint.type}, expected {expected}")
        axis = np.array([1.0, 0.0, 0.0]) if joint.axis is None else np.asarray(joint.axis, dtype=float)
        if expected == "revolute" and not np.allclose(axis, (0.0, 0.0, 1.0)):
            raise ValueError(f"{data['urdf']}: joint {name!r} turns about {axis.tolist()}, expected its z axis")
        if joint.parent not in links:
            raise ValueError(
                f"{data['urdf']}: joint {name!r} hangs from {joint.parent!r}, not from the chain before it"
            )
        origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin, dtype=float)
        chain.append((None if name == GRIPPER_FRAME_JOINT else name, joint.parent, joint.child, origin))
        links.add(joint.child)

    points = {}
    for name, point in data["points"].items():
        if point["link"] not in links:
            raise ValueError(f"{path.name}: point {name!r} is on {point['link']!r}, not a link of the chain")
        offset = tuple(float(value) for value in point["offset"])
        radius = float(point["radius"])
        if len(offset) != 3 or not all(math.isfinite(value) for value in offset):
            raise ValueError(f"{path.name}: point {name!r}: offset must be three finite numbers, got {point['offset']}")
        if not (math.isfinite(radius) and radius >= 0):
            raise ValueError(f"{path.name}: point {name!r}: radius must be >= 0, got {point['radius']}")
        points[name] = ArmPoint(point["link"], offset, radius)
    return Arm(tuple(chain), points)


DEFAULT_ARM = load_arm()
# The points the workspace check uses (kinematics.json).
POINTS = DEFAULT_ARM.points


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.eye(4)
    rotation[:2, :2] = [[c, -s], [s, c]]
    return rotation


def joint_value(q: Mapping[str, float], joint: str) -> float:
    """The position of `joint` in `q`, keyed `"<joint>.pos"` or by joint name. KeyError when neither is there."""
    key = f"{joint}{SUFFIX}"
    if key in q:
        return float(q[key])
    if joint in q:
        return float(q[joint])
    raise KeyError(f"No position for joint {joint!r}: expected key {key!r} or {joint!r}.")


class ArmPoints:
    """The base-frame positions of the arm's points for given joint positions (model radians).

    arm: the chain and points; defaults to the packaged ones (`DEFAULT_ARM`, whose points are `POINTS`).
    """

    def __init__(self, arm: Arm = DEFAULT_ARM):
        self.arm = arm
        self.points = arm.points

    def link_frames(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """4x4 base-frame transform of every link, for the joint positions `q` (every joint in `JOINTS`)."""
        frames = {BASE_LINK: np.eye(4)}
        for joint, parent, child, origin in self.arm.chain:
            frame = frames[parent] @ origin
            frames[child] = frame if joint is None else frame @ _rot_z(joint_value(q, joint))
        return frames

    def positions(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """Base-frame position (x, y, z) of every point in `points`, in metres."""
        frames = self.link_frames(q)
        return {
            name: frames[point.link][:3, :3] @ np.asarray(point.offset) + frames[point.link][:3, 3]
            for name, point in self.points.items()
        }
