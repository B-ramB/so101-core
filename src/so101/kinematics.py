"""Forward kinematics of the SO-101 follower for the safety checks: numpy + yourdfpy, no mujoco.

`ArmPoints().positions(q)` returns, in the base frame (base_link at the origin, x forward, z up, metres), a few points
of the arm that can hit the table: the elbow and wrist joints, the gripper frame, the two jaw tips and points spread
over the gripper body and the moving jaw. `q` is in model radians, keyed by joint name or `"<joint>.pos"`, so an
observation or an action works directly. `position_array(q)` returns the same points as one array and `jacobian(q)`
adds their exact derivatives per joint.

Each point has a clearance `radius`: the elbow and wrist points sit on the joint axes, and the servo housings around
them stick out by about that much. `so101.safety.Workspace` keeps every point's sphere inside the workspace.
`fingertip` marks the points near a jaw tip, the only part of the arm that is meant to touch things.

Where the numbers come from (`active_arm()`, following so101_config/description.json, see `so101.description`):
- the joint origins and ranges: the follower URDF in use, the same file the MuJoCo model and the Rerun views use
  (by default the stock so101_config/urdf/so101_new_calib.urdf), parsed with yourdfpy without its meshes. Any arm with
  the SO-101 joints works, e.g. one with longer links. When the stock URDF has not been fetched yet, the copy shipped
  in the package (so101/defaults/so101.urdf) is used, with a warning;
- the points, their links, offsets and radii: kinematics.json (the packaged one, whose `_help` says how each was
  established, or your own). It records the fingerprint of the URDF its points were checked against; with another
  URDF the points are still used, with a warning to run `uv run --extra sim so101-urdf check` (`so101.sim.check`).
"""

import functools
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yourdfpy

from so101.conventions import JOINTS
from so101.description import RobotDescription, warn
from so101.utils.paths import FALLBACK_URDF, KINEMATICS_DEFAULTS_PATH, pretty

SUFFIX = ".pos"
BASE_LINK = "base_link"
# The fixed joint that places the URDF's gripper-tip frame (gripper_frame_link) on gripper_link.
GRIPPER_FRAME_JOINT = "gripper_frame_joint"
# The points at the ends of the two jaws. Every point within FINGERTIP_DISTANCE (m) of one of them, on the same rigid
# part, is a fingertip (`ArmPoint.fingertip`).
JAW_TIPS = ("fixed_jaw_tip", "moving_jaw_tip")
FINGERTIP_DISTANCE = 0.03


@dataclass(frozen=True)
class ArmPoint:
    """A point on the arm: `offset` in the frame of `link`, with a clearance `radius` (metres).

    `fingertip`: the point is within `FINGERTIP_DISTANCE` of a jaw tip, on the same rigid part. `load_arm` sets it.
    """

    link: str
    offset: tuple[float, float, float]
    radius: float
    fingertip: bool = False


@dataclass(frozen=True)
class Arm:
    """The kinematic chain and the checked points, as `load_arm` reads them.

    `chain` lists (joint, parent link, child link, origin) from the base out, in `JOINTS` order, followed by the fixed
    gripper-frame joint (joint None). `origin` is the URDF <origin> as a 4x4 transform; every movable joint turns about
    its own z axis. `joint_ranges` maps each joint to its URDF (lower, upper) limit in radians.

    `urdf` and `points_path` are the files it was read from; `urdf_sha256` is the URDF's fingerprint and
    `checked_sha256` the one recorded in the points file (`checked`: the points were checked against this URDF).
    """

    chain: tuple[tuple[str | None, str, str, np.ndarray], ...]
    points: dict[str, ArmPoint]
    joint_ranges: dict[str, tuple[float, float]]
    urdf: Path
    points_path: Path
    urdf_sha256: str
    checked_sha256: str | None

    @property
    def checked(self) -> bool:
        return self.checked_sha256 == self.urdf_sha256


def urdf_sha256(urdf: Path) -> str:
    """The fingerprint of a URDF file: the sha256 of its bytes."""
    return hashlib.sha256(Path(urdf).read_bytes()).hexdigest()


def load_arm(path: Path = KINEMATICS_DEFAULTS_PATH, urdf_path: Path = FALLBACK_URDF) -> Arm:
    """Read the arm points at `path` (a kinematics.json) and the follower URDF at `urdf_path`.

    ValueError when the URDF does not have the SO-101 joints as a chain of revolute joints about z (plus the fixed
    gripper-frame joint), or a point does not fit. A URDF other than the one the points were checked against is not an
    error here (`Arm.checked`; `active_arm` warns).
    """
    data = json.loads(path.read_text())
    name = pretty(urdf_path)
    urdf = yourdfpy.URDF.load(
        urdf_path,
        build_scene_graph=False,
        build_collision_scene_graph=False,
        load_meshes=False,
        load_collision_meshes=False,
    )
    joints = {joint.name: joint for joint in urdf.robot.joints}
    links = {BASE_LINK}
    chain = []
    ranges = {}
    for joint_name in (*JOINTS, GRIPPER_FRAME_JOINT):
        joint = joints.get(joint_name)
        if joint is None:
            raise ValueError(f"{name}: no joint {joint_name!r}")
        expected = "fixed" if joint_name == GRIPPER_FRAME_JOINT else "revolute"
        if joint.type != expected:
            raise ValueError(f"{name}: joint {joint_name!r} is {joint.type}, expected {expected}")
        axis = np.array([1.0, 0.0, 0.0]) if joint.axis is None else np.asarray(joint.axis, dtype=float)
        if expected == "revolute" and not np.allclose(axis, (0.0, 0.0, 1.0)):
            raise ValueError(f"{name}: joint {joint_name!r} turns about {axis.tolist()}, expected its z axis")
        if joint.parent not in links:
            raise ValueError(f"{name}: joint {joint_name!r} hangs from {joint.parent!r}, not from the chain before it")
        if expected == "revolute":
            limit = joint.limit
            if limit is None or limit.lower is None or limit.upper is None or not limit.lower < limit.upper:
                raise ValueError(f"{name}: joint {joint_name!r} has no <limit lower=... upper=...>")
            ranges[joint_name] = (float(limit.lower), float(limit.upper))
        origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin, dtype=float)
        chain.append((None if joint_name == GRIPPER_FRAME_JOINT else joint_name, joint.parent, joint.child, origin))
        links.add(joint.child)

    points = {}
    for point_name, point in data["points"].items():
        if point["link"] not in links:
            raise ValueError(
                f"{path.name}: point {point_name!r} is on {point['link']!r}, not a link of the chain in {name}"
            )
        offset = tuple(float(value) for value in point["offset"])
        radius = float(point["radius"])
        if len(offset) != 3 or not all(math.isfinite(value) for value in offset):
            raise ValueError(
                f"{path.name}: point {point_name!r}: offset must be three finite numbers, got {point['offset']}"
            )
        if not (math.isfinite(radius) and radius >= 0):
            raise ValueError(f"{path.name}: point {point_name!r}: radius must be >= 0, got {point['radius']}")
        points[point_name] = ArmPoint(point["link"], offset, radius)
    points = _mark_fingertips(points, chain)
    checked = (data.get("checked") or {}).get("urdf_sha256")
    return Arm(tuple(chain), points, ranges, Path(urdf_path), Path(path), urdf_sha256(urdf_path), checked)


def _mark_fingertips(points: dict[str, ArmPoint], chain) -> dict[str, ArmPoint]:
    """`points` with `fingertip` set on those within FINGERTIP_DISTANCE of a jaw tip, on the same rigid part.

    The gripper frame is fixed to the gripper body, so its points are compared in the gripper body's frame.
    """
    fixed = {child: (parent, origin) for joint, parent, child, origin in chain if joint is None}

    def on_part(point: ArmPoint) -> tuple[str, np.ndarray]:
        if point.link not in fixed:
            return point.link, np.asarray(point.offset)
        parent, origin = fixed[point.link]
        return parent, origin[:3, :3] @ np.asarray(point.offset) + origin[:3, 3]

    tips = [on_part(points[name]) for name in JAW_TIPS if name in points]
    marked = {}
    for name, point in points.items():
        part, offset = on_part(point)
        near = any(part == link and np.linalg.norm(offset - tip) <= FINGERTIP_DISTANCE for link, tip in tips)
        marked[name] = replace(point, fingertip=near)
    return marked


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def active_arm() -> Arm:
    """The arm of the robot description in use (so101_config/description.json), read once per file version.

    Warns (a print, once per file version) when it uses the packaged fallback URDF, and when the URDF is not the one
    the points were checked against. FileNotFoundError when a custom description's URDF is missing.
    """
    description = RobotDescription.load()
    urdf, fallback = description.safety_urdf()
    points = description.kinematics
    return _load_active(urdf.resolve(), _stamp(urdf), points.resolve(), _stamp(points), fallback)


@functools.lru_cache(maxsize=8)
def _load_active(urdf: Path, urdf_stamp, points: Path, points_stamp, fallback: bool) -> Arm:
    arm = load_arm(points, urdf)
    if fallback:
        warn(
            f"no follower URDF at {pretty(RobotDescription.load().follower_urdf)}: the safety checks use the "
            "SO-101 URDF shipped with so101 instead. Fetch the URDFs with `uv run so101-fetch-urdfs` so they use "
            "the same file as the sim and the views."
        )
    if not arm.checked:
        warn(
            f"the arm points in {pretty(points)} were not checked against {pretty(urdf)}. The safety checks use them "
            "anyway; check them with `uv run --extra sim so101-urdf check`."
        )
    return arm


def reset_active_arm() -> None:
    """Forget the arms `active_arm` read (they are reloaded, and warn again, on the next call)."""
    _load_active.cache_clear()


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

    arm: the chain and points; defaults to the ones in use (`active_arm()`).

    `names`, `radii` and `fingertips` describe the rows of `position_array` and `jacobian`, in the order of `points`.
    """

    def __init__(self, arm: Arm | None = None):
        arm = arm if arm is not None else active_arm()
        self.arm = arm
        self.points = arm.points
        self.names = tuple(arm.points)
        self.radii = np.array([point.radius for point in arm.points.values()])
        self.fingertips = np.array([point.fingertip for point in arm.points.values()], dtype=bool)
        self._offsets = np.array([point.offset for point in arm.points.values()]).reshape(-1, 3)
        # link -> the rows of its points, and link -> the joints between it and the base
        self._rows: dict[str, list[int]] = {}
        for row, point in enumerate(arm.points.values()):
            self._rows.setdefault(point.link, []).append(row)
        moved_by: dict[str, frozenset[str]] = {BASE_LINK: frozenset()}
        for joint, parent, child, _ in arm.chain:
            moved_by[child] = moved_by[parent] | ({joint} if joint is not None else set())
        # For each joint of `JOINTS`: the link it turns, and which points move with it
        turns = {joint: child for joint, _, child, _ in arm.chain}
        self._turned_links = [turns[joint] for joint in JOINTS]
        self._tip_link = arm.chain[-1][2]
        self._moves_tip = np.array([joint in moved_by[self._tip_link] for joint in JOINTS])
        self._moved = np.array([[joint in moved_by[p.link] for joint in JOINTS] for p in arm.points.values()], dtype=bool)

    def link_frames(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """4x4 base-frame transform of every link, for the joint positions `q` (every joint in `JOINTS`)."""
        frames = {BASE_LINK: np.eye(4)}
        for joint, parent, child, origin in self.arm.chain:
            frame = frames[parent] @ origin
            frames[child] = frame if joint is None else frame @ _rot_z(joint_value(q, joint))
        return frames

    def _positions(self, frames: Mapping[str, np.ndarray]) -> np.ndarray:
        positions = np.empty((len(self.names), 3))
        for link, rows in self._rows.items():
            frame = frames[link]
            positions[rows] = self._offsets[rows] @ frame[:3, :3].T + frame[:3, 3]
        return positions

    def positions(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """Base-frame position (x, y, z) of every point in `points`, in metres."""
        return dict(zip(self.names, self.position_array(q), strict=True))

    def position_array(self, q: Mapping[str, float]) -> np.ndarray:
        """`positions` as one array: a row (x, y, z) per point, in the order of `names`."""
        return self._positions(self.link_frames(q))

    def jacobian(self, q: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """`position_array(q)` and its exact derivatives, from one pass over the chain.

        The derivatives have shape (points, 3, joints), in metres per radian: `[i, :, j]` is how point `names[i]` moves
        per radian of `JOINTS[j]`. Every joint turns about the z axis of the link it moves, so that is the axis crossed
        with the vector from the joint to the point, and zero for the points the joint does not move.
        """
        positions, derivatives, _, _ = self._linearize(q)
        return positions, derivatives

    def tip_jacobian(self, q: Mapping[str, float], lever: float) -> tuple[np.ndarray, ...]:
        """`jacobian(q)`, plus the pose of the gripper tip as 9 numbers in metres and their derivatives (9, joints).

        The 9 numbers are the position of the gripper frame, and its x and z axes times `lever`. The distance between
        two of these vectors is the distance between the tips, plus `lever` metres per radian (for small angles) of
        difference in orientation. It is smooth everywhere, unlike an angle.
        """
        positions, derivatives, axes, frames = self._linearize(q)
        tip = frames[self._tip_link]
        arms = np.array([lever * tip[:3, 0], lever * tip[:3, 2]])
        pose = np.concatenate([tip[:3, 3], arms.ravel()])
        turned = np.array([frames[link][:3, 3] for link in self._turned_links])
        moved = np.array([np.cross(axes, tip[:3, 3] - turned), np.cross(axes, arms[0]), np.cross(axes, arms[1])])
        moved[:, ~self._moves_tip] = 0.0
        return positions, derivatives, pose, moved.transpose(0, 2, 1).reshape(9, -1)

    def _linearize(self, q: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """The points, their derivatives, the axis of every joint (joints, 3) and the link frames."""
        frames = self.link_frames(q)
        positions = self._positions(frames)
        turned = np.array([frames[link] for link in self._turned_links])
        axes, origins = turned[:, :3, 2], turned[:, :3, 3]
        per_joint = np.cross(axes[None], positions[:, None] - origins[None])  # (points, joints, 3)
        derivatives = np.where(self._moved[..., None], per_joint, 0.0).transpose(0, 2, 1)
        return positions, derivatives, axes, frames
