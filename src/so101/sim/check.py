"""Check the safety layer's arm points against a follower URDF in MuJoCo: `uv run --extra sim so101-urdf check`.

`so101.kinematics` computes the arm points with its own forward kinematics from the URDF (numpy + yourdfpy, no
meshes) and offsets measured on the stock meshes (kinematics.json). This checks both against the MuJoCo model
generated from the same URDF, with its meshes:

- links: every link frame of the kinematic chain matches its MuJoCo body, in random poses;
- points: every point is its offset in its MuJoCo body;
- mesh points: a point with an offset (the jaw tips and the other gripper points) is a vertex of its link's meshes, to
  within 1 mm. When it is not (e.g. another gripper), the vertex farthest in the same direction is suggested as its new
  offset;
- mesh coverage: no part of the gripper body or the moving jaw sticks out more than 6 mm past the checked points, in any
  direction, so it can't cross a workspace edge (table, wall, reach) by more than that while every point is inside;
- base: the lowest point of the base is not above z = 0, the table plane the workspace assumes;
- joint limits: the soft joint limits in safety.json lie inside the URDF's joint ranges.

When everything passes, `record` writes the URDF's fingerprint into the arm-points file in use, so the safety checks
stop warning that the points were not checked against it.
"""

import json
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from so101.conventions import JOINTS
from so101.description import RobotDescription
from so101.kinematics import Arm, ArmPoints, load_arm, reset_active_arm
from so101.safety import SafetyLimits
from so101.sim.model import ROBOT_XML, ensure_model, load_model
from so101.utils.paths import KINEMATICS_CONFIG_PATH, SAFETY_CONFIG_PATH, pretty

POSES = 50
FRAME_POSITION_TOLERANCE = 1e-5  # m
FRAME_ROTATION_TOLERANCE = 1e-4
POINT_TOLERANCE = 1e-3  # m
MESH_TOLERANCE = 1e-3  # m: a mesh point within this of a mesh vertex
COVERAGE_TOLERANCE = 6e-3  # m: how far a gripper mesh may stick out past the checked points
COVERAGE_DIRECTIONS = 5000
# The parts whose meshes the points must cover: the links that carry the points, and the link with the meshes. The
# gripper frame is fixed to the gripper body.
COVERED_PARTS = {
    "gripper_link": ("gripper_link", "gripper_frame_link"),
    "moving_jaw_so101_v1_link": ("moving_jaw_so101_v1_link",),
}
BASE_TOLERANCE = 1e-4  # m: how far above z = 0 the bottom of the base may be


@dataclass(frozen=True)
class Result:
    """One check: its `name`, whether it passed, and what was found."""

    name: str
    ok: bool
    detail: str


def random_poses(arm: Arm, n: int = POSES, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield {joint: rng.uniform(lower, upper) for joint, (lower, upper) in arm.joint_ranges.items()}


def set_pose(model: mujoco.MjModel, data: mujoco.MjData, q) -> None:
    for joint, value in q.items():
        data.qpos[model.joint(joint).qposadr[0]] = value
    mujoco.mj_kinematics(model, data)


def mesh_vertices(model: mujoco.MjModel, link: str) -> np.ndarray:
    """The vertices of every mesh geom of the body `link`, in that body's frame (N x 3)."""
    body = model.body(link).id
    vertices = []
    for geom in np.flatnonzero((model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        vertices.append(model.mesh_vert[start : start + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom])
    return np.concatenate(vertices) if vertices else np.zeros((0, 3))


def suggest_offset(vertices: np.ndarray, offset) -> np.ndarray:
    """The vertex farthest along the direction of `offset`, rounded to 0.1 mm: where a tip measured that way would be."""
    direction = np.asarray(offset, dtype=float)
    direction /= np.linalg.norm(direction)
    return np.round(vertices[np.argmax(vertices @ direction)], 4)


def check_links(arm: Arm, model: mujoco.MjModel) -> Result:
    data = mujoco.MjData(model)
    points = ArmPoints(arm)
    worst = 0.0
    for q in random_poses(arm):
        set_pose(model, data, q)
        for link, frame in points.link_frames(q).items():
            body = data.body(link)
            worst = max(worst, np.abs(frame[:3, 3] - body.xpos).max())
            if np.abs(frame[:3, :3] - body.xmat.reshape(3, 3)).max() > FRAME_ROTATION_TOLERANCE:
                return Result("links", False, f"{link}: its rotation differs from MuJoCo's")
            if worst > FRAME_POSITION_TOLERANCE:
                return Result("links", False, f"{link}: {worst * 1000:.3f} mm from MuJoCo's")
    return Result("links", True, f"{len(arm.chain)} joints, {POSES} random poses, within {worst * 1e6:.1f} µm")


def check_points(arm: Arm, model: mujoco.MjModel) -> Result:
    data = mujoco.MjData(model)
    points = ArmPoints(arm)
    for q in random_poses(arm, seed=1):
        set_pose(model, data, q)
        for name, position in points.positions(q).items():
            point = arm.points[name]
            body = data.body(point.link)
            expected = body.xmat.reshape(3, 3) @ np.asarray(point.offset) + body.xpos
            error = np.linalg.norm(position - expected)
            if error > POINT_TOLERANCE:
                return Result("points", False, f"{name}: {error * 1000:.2f} mm from its MuJoCo body")
    return Result("points", True, f"{len(arm.points)} points on their MuJoCo bodies")


def check_mesh_points(arm: Arm, model: mujoco.MjModel) -> Result:
    found, wrong = [], []
    for name, point in arm.points.items():
        if not any(point.offset):
            continue  # on the link origin (a joint axis or the URDF's gripper frame), nothing to measure
        vertices = mesh_vertices(model, point.link)
        if not len(vertices):
            wrong.append(f"{name}: {point.link} has no meshes to check its offset against")
            continue
        distance = np.linalg.norm(vertices - point.offset, axis=1).min()
        if distance <= MESH_TOLERANCE:
            found.append(distance)
        else:
            suggestion = suggest_offset(vertices, point.offset).tolist()
            wrong.append(
                f"{name}: {distance * 1000:.1f} mm from the nearest vertex of {point.link}'s meshes; "
                f"the farthest vertex in its direction is offset {suggestion} (set it in {pretty(arm.points_path)})"
            )
    if wrong:
        return Result("mesh points", False, "; ".join(wrong))
    if not found:
        return Result("mesh points", True, "no offsets to check")
    return Result("mesh points", True, f"{len(found)} points on a mesh vertex, within {max(found) * 1000:.2f} mm")


def check_coverage(arm: Arm, model: mujoco.MjModel) -> Result:
    """How far each gripper part reaches past its checked points, over directions all around it.

    A straight workspace edge meets a part at its farthest vertex in the direction of that edge. The two parts are
    checked on their own, so the result holds for every pose and every opening of the gripper.
    """
    directions = np.random.default_rng(0).normal(size=(COVERAGE_DIRECTIONS, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    frames = ArmPoints(arm).link_frames(dict.fromkeys(JOINTS, 0.0))
    covered, wrong = [], []
    for part, links in COVERED_PARTS.items():
        vertices = mesh_vertices(model, part)
        points = [point for point in arm.points.values() if point.link in links]
        if not len(vertices) or not points:
            wrong.append(f"{part} has no {'points' if len(vertices) else 'meshes'}")
            continue
        vertices = vertices[ConvexHull(vertices).vertices]
        to_part = np.linalg.inv(frames[part])
        offsets = np.array([(to_part @ frames[point.link] @ [*point.offset, 1.0])[:3] for point in points])
        radii = np.array([point.radius for point in points])
        reach = vertices @ directions.T
        gaps = reach.max(axis=0) - (offsets @ directions.T + radii[:, None]).max(axis=0)
        worst = int(np.argmax(gaps))
        if gaps[worst] <= COVERAGE_TOLERANCE:
            covered.append(f"{part} {max(gaps[worst], 0.0) * 1000:.1f} mm")
        else:
            missing = np.round(vertices[np.argmax(reach[:, worst])], 4).tolist()
            wrong.append(
                f"{part} sticks out {gaps[worst] * 1000:.1f} mm past its points; add a point at offset {missing} "
                f"to {pretty(arm.points_path)}"
            )
    if wrong:
        return Result("mesh coverage", False, "; ".join(wrong))
    return Result("mesh coverage", True, "sticks out past the points at most: " + ", ".join(covered))


def check_base(model: mujoco.MjModel) -> Result:
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    vertices = mesh_vertices(model, "base_link")
    if not len(vertices):
        return Result("base", False, "base_link has no meshes")
    body = data.body("base_link")
    lowest = float((vertices @ body.xmat.reshape(3, 3).T + body.xpos)[:, 2].min())
    if lowest > BASE_TOLERANCE:
        return Result(
            "base",
            False,
            f"the bottom of the base is {lowest * 1000:.1f} mm above z = 0: the workspace takes the table as z = 0, "
            "so z_min would give less clearance than it says",
        )
    return Result("base", True, f"the bottom of the base is at z = {lowest * 1000:.1f} mm (the table is z = 0)")


def check_limits(arm: Arm, safety_path: Path = SAFETY_CONFIG_PATH) -> Result:
    try:
        SafetyLimits.load(safety_path, arm=arm)
    except ValueError as e:
        return Result("joint limits", False, str(e))
    return Result("joint limits", True, f"{pretty(safety_path)} lies inside the URDF's joint ranges")


def run(
    description: RobotDescription, safety_path: Path = SAFETY_CONFIG_PATH, dest: Path | None = None
) -> tuple[Arm | None, list[Result]]:
    """Run every check on the description's follower URDF and arm points. Returns the arm (None when its files do not
    fit) and the results. The MuJoCo model is generated into `dest` (a temp dir by default)."""
    if not description.follower_urdf.exists():
        raise FileNotFoundError(f"No URDF found at {pretty(description.follower_urdf)}. {description.missing_hint()}")
    try:
        arm = load_arm(description.kinematics, description.follower_urdf)
    except ValueError as e:
        return None, [Result("structure", False, str(e))]
    results = [Result("structure", True, f"{pretty(arm.urdf)} has the SO-101 joints as a chain")]
    with tempfile.TemporaryDirectory(prefix="so101-check-") as tmp:
        target = dest if dest is not None else Path(tmp)
        model = load_model(ROBOT_XML, arm.urdf, ensure_model(arm.urdf, target))
    results += [check_links(arm, model), check_points(arm, model), check_mesh_points(arm, model)]
    results += [check_coverage(arm, model), check_base(model), check_limits(arm, safety_path)]
    return arm, results


def record(description: RobotDescription, arm: Arm, path: Path = KINEMATICS_CONFIG_PATH) -> Path | None:
    """Record that `arm`'s points were checked against its URDF, in the arm-points file of `description`.

    The packaged points file is never written: when the description uses it, it is copied to `path` first and
    description.json is pointed at the copy. Returns the file written, or None when the fingerprint was already there.
    """
    if arm.checked:
        return None
    target = description.kinematics
    if description.packaged_kinematics:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(description.kinematics, path)
        replace(description, kinematics=path).save()
        target = path
    data = json.loads(target.read_text())
    data["checked"] = {"urdf_sha256": arm.urdf_sha256}
    target.write_text(json.dumps(data, indent=4) + "\n")
    reset_active_arm()
    return target
