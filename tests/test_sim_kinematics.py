"""so101.kinematics against the MuJoCo model generated from the same URDF: `so101.sim.check`, the checks behind
`uv run --extra sim so101-urdf check`, on the stock follower URDF of this checkout.

Needs the `sim` extra and the URDFs, like test_sim_model.py; the model is generated into a temp dir.
"""

import json
import shutil

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from so101.description import RobotDescription
from so101.kinematics import ArmPoints, load_arm
from so101.safety import SafetyLimits, Workspace
from so101.utils.paths import CONFIG_DIR_NAME, KINEMATICS_DEFAULTS_PATH, find_project_root

mujoco = pytest.importorskip("mujoco")
from so101.sim import check
from so101.sim.model import ROBOT_XML, ensure_model, load_model

pytestmark = pytest.mark.sim

URDF = find_project_root() / CONFIG_DIR_NAME / "urdf" / "so101_new_calib.urdf"


@pytest.fixture(scope="module")
def stock():
    if not URDF.exists():
        pytest.skip(f"no URDF at {URDF}; run `uv run so101-fetch-urdfs`")
    return RobotDescription(URDF, None, KINEMATICS_DEFAULTS_PATH)


@pytest.fixture(scope="module")
def model(stock, tmp_path_factory):
    return load_model(ROBOT_XML, URDF, ensure_model(URDF, tmp_path_factory.mktemp("model")))


@pytest.fixture(scope="module")
def results(stock, tmp_path_factory):
    arm, results = check.run(stock, dest=tmp_path_factory.mktemp("mujoco"))
    return arm, {result.name: result for result in results}


@pytest.mark.parametrize("name", ["structure", "links", "points", "mesh points", "mesh coverage", "base", "joint limits"])
def test_the_stock_urdf_passes(results, name):
    _, by_name = results
    assert by_name[name].ok, by_name[name].detail


def test_the_packaged_urdf_is_the_fetched_one(results):
    """The packaged fallback must stay an unchanged copy of the stock URDF: if this fails upstream changed it. Copy the
    fetched file over so101/defaults/so101.urdf and update `checked` in so101/defaults/kinematics.json."""
    arm, _ = results
    assert arm.checked


GRIPPER = ("gripper_link", "moving_jaw_so101_v1_link")
MOVING = ("upper_arm_link", "lower_arm_link", "wrist_link", *GRIPPER)


@pytest.mark.parametrize(
    ("bounds", "links"),
    [
        # The table and the reach limit: the whole arm. The side and top limits: the gripper only, because the upper
        # arm and the servos at the elbow and wrist can stick out further (docs/safety.md).
        ({"z_min": 0.01}, MOVING),
        ({"r_max": 0.35}, MOVING),
        ({"x_max": 0.33}, GRIPPER),
        ({"y_max": 0.2}, GRIPPER),
        ({"y_min": -0.2}, GRIPPER),
        ({"z_max": 0.3}, GRIPPER),
    ],
    ids=lambda value: next(iter(value)) if isinstance(value, dict) else "",
)
def test_no_mesh_sticks_out_more_than_6_mm_past_a_limit(stock, model, bounds, links):
    """Random poses with every checked point inside the limit, the nearest one within 1 cm of it."""
    arm = load_arm(stock.kinematics, stock.follower_urdf)
    vertices = {}
    for link in links:
        mesh = check.mesh_vertices(model, link)
        vertices[link] = mesh[ConvexHull(mesh).vertices]
    points, workspace = ArmPoints(arm), Workspace(**bounds)
    name, value = next(iter(bounds.items()))
    nearer = Workspace(**{name: value + (0.01 if name.endswith("_min") else -0.01)})
    limits = SafetyLimits.defaults().joint_limits
    rng = np.random.default_rng(0)
    close = 0
    while close < 200:
        q = {joint: rng.uniform(*limits[joint]) for joint in limits}
        positions = points.positions(q)
        if workspace.arm_excess(positions, arm.points) > 0 or nearer.arm_excess(positions, arm.points) == 0:
            continue
        close += 1
        frames = points.link_frames(q)
        for link, mesh in vertices.items():
            x, y, z = (mesh @ frames[link][:3, :3].T + frames[link][:3, 3]).T
            coordinate = {"x": x, "y": y, "z": z, "r": np.hypot(x, y)}[name[0]]
            past = value - coordinate.min() if name.endswith("_min") else coordinate.max() - value
            assert past <= 0.006, (link, past, q)


def test_a_part_without_enough_points_fails_with_a_suggestion(stock, tmp_path):
    """The five points from before the gripper was covered."""
    data = json.loads(KINEMATICS_DEFAULTS_PATH.read_text())
    old = ("elbow", "wrist", "gripper_frame", "fixed_jaw_tip", "moving_jaw_tip")
    data["points"] = {name: data["points"][name] for name in old}
    points = tmp_path / "kinematics.json"
    points.write_text(json.dumps(data))
    _, results = check.run(RobotDescription(URDF, None, points), dest=tmp_path / "mujoco")
    coverage = next(result for result in results if result.name == "mesh coverage")
    assert not coverage.ok
    assert "gripper_link sticks out" in coverage.detail and "add a point at offset [" in coverage.detail


def test_the_base_sits_just_below_z_0(results):
    """The workspace takes the table as z = 0. The URDF puts the bottom of the base 2.4 mm below that, so z = 0 is
    2.4 mm above a real table: a little extra clearance, never less (docs/safety.md)."""
    _, by_name = results
    assert "z = -2.4 mm" in by_name["base"].detail


def test_the_suggested_offsets_are_near_the_measured_jaw_tips(stock, tmp_path):
    """For another gripper, `check` suggests the vertex farthest in the old offset's direction; on the stock jaws that
    lands within a few mm of the measured tips."""
    arm = load_arm(stock.kinematics, stock.follower_urdf)
    model = load_model(ROBOT_XML, URDF, ensure_model(URDF, tmp_path))
    for name in ("fixed_jaw_tip", "moving_jaw_tip"):
        point = arm.points[name]
        suggestion = check.suggest_offset(check.mesh_vertices(model, point.link), point.offset)
        assert np.linalg.norm(suggestion - point.offset) < 0.003, name


def test_a_moved_jaw_tip_fails_with_a_suggestion(stock, tmp_path):
    data = json.loads(KINEMATICS_DEFAULTS_PATH.read_text())
    data["points"]["fixed_jaw_tip"]["offset"] = [0.0, 0.0, -0.13]  # 2.5 cm past the jaw
    points = tmp_path / "kinematics.json"
    points.write_text(json.dumps(data))
    _, results = check.run(RobotDescription(URDF, None, points), dest=tmp_path / "mujoco")
    mesh = next(result for result in results if result.name == "mesh points")
    assert not mesh.ok
    assert "fixed_jaw_tip" in mesh.detail and "offset [" in mesh.detail


def test_record_writes_the_fingerprint_to_a_copy_of_the_packaged_points(stock, tmp_path, monkeypatch):
    """A changed URDF (here: the stock one with a comment added) is recorded in so101_config/kinematics.json, and
    description.json is pointed at that copy; the packaged file is never written."""
    changed = tmp_path / "urdf" / "arm.urdf"
    changed.parent.mkdir()
    changed.write_text(URDF.read_text() + "<!-- changed -->\n")
    shutil.copytree(URDF.parent / "assets", changed.parent / "assets")
    description = RobotDescription(changed, None, KINEMATICS_DEFAULTS_PATH)
    packaged = KINEMATICS_DEFAULTS_PATH.read_text()
    arm, results = check.run(description, dest=tmp_path / "mujoco")
    assert all(result.ok for result in results) and not arm.checked

    written = check.record(description, arm, path=tmp_path / "kinematics.json")
    assert written == tmp_path / "kinematics.json"
    assert KINEMATICS_DEFAULTS_PATH.read_text() == packaged
    assert RobotDescription.load().kinematics == written
    assert load_arm(written, changed).checked
    assert check.record(RobotDescription.load(), load_arm(written, changed)) is None  # already recorded
