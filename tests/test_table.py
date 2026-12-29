"""so101.table and so101-measure-table: tapping the table in the sim, and storing what was found.

The sim tests need the `sim` extra and the URDFs, like test_sim_follower.py; the model is generated into a temp dir.
"""

import json
from dataclasses import replace

import pytest

import so101.cli.measure_table as cli
from so101.conventions import JOINTS
from so101.safety import SafetyLimits, WorkspaceLimit
from so101.table import (
    Spot,
    TableNotFoundError,
    measure_table,
    recommended_z_min,
    save_z_min,
    table_height,
    unevenness,
)
from so101.utils.paths import CONFIG_DIR_NAME, find_project_root

URDF = find_project_root() / CONFIG_DIR_NAME / "urdf" / "so101_new_calib.urdf"
LIMITS = SafetyLimits.defaults()
SPOTS = [Spot(0.2, 0.0, 0.001), Spot(0.3, 0.0, 0.0034), Spot(0.3, 0.1, None)]


def test_the_highest_spot_counts():
    assert table_height(SPOTS) == 0.0034
    assert unevenness(SPOTS) == pytest.approx(0.0024)
    assert recommended_z_min(0.0034, LIMITS) == pytest.approx(0.0134)
    no_touch = replace(LIMITS, workspace_limit=WorkspaceLimit(touch_depth=0.0))
    assert recommended_z_min(0.0034, no_touch) == pytest.approx(0.0134)  # 1 cm above it, not on it


def test_save_z_min_keeps_the_other_settings(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace": {"x_max": 0.4}, "max_step": {"gripper": 0.2}}))
    save_z_min(0.0134, path)
    assert json.loads(path.read_text()) == {"workspace": {"x_max": 0.4, "z_min": 0.0134}, "max_step": {"gripper": 0.2}}
    assert SafetyLimits.load(path).workspace.z_min == 0.0134


@pytest.mark.parametrize(("answers", "stored"), [(["y", "n"], False), (["y", ""], False), (["y", "y"], True)])
def test_nothing_is_written_without_confirmation(tmp_path, monkeypatch, capsys, answers, stored):
    path, answers = tmp_path / "safety.json", iter(answers)
    monkeypatch.setattr(cli, "SAFETY_CONFIG_PATH", path)
    monkeypatch.setattr(cli, "save_z_min", lambda z_min: save_z_min(z_min, path))
    monkeypatch.setattr(cli, "make_robot", lambda sim: object())
    monkeypatch.setattr(cli, "measure_table", lambda robot, limits, hz, report: SPOTS)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr("sys.argv", ["so101-measure-table", "--sim"])
    cli.main()
    assert path.exists() == stored
    assert "some spots had no table" in capsys.readouterr().out
    if stored:
        assert SafetyLimits.load(path).workspace.z_min == pytest.approx(0.0134)


def test_nothing_moves_before_the_table_is_clear(monkeypatch):
    monkeypatch.setattr(cli, "make_robot", lambda sim: pytest.fail("moved"))
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    monkeypatch.setattr("sys.argv", ["so101-measure-table"])
    with pytest.raises(SystemExit, match="Nothing was moved"):
        cli.main()


# --- In the sim -----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    pytest.importorskip("mujoco")
    from so101.sim.model import ensure_model

    if not URDF.exists():
        pytest.skip(f"no URDF at {URDF}; run `uv run so101-fetch-urdfs`")
    return ensure_model(URDF, tmp_path_factory.mktemp("mujoco"))


def sim_with_table(model_dir, height, offsets=None):
    """The sim arm with its table at `height` (m), and joints that are `offsets` {joint: radians} off."""
    from so101.sim.follower import MujocoFollower

    offsets = {f"{joint}.pos": value for joint, value in (offsets or {}).items()}

    class Miscalibrated(MujocoFollower):
        def get_observation(self):
            return {key: value + offsets.get(key, 0.0) for key, value in super().get_observation().items()}

        def send_action(self, action):
            sent = super().send_action({key: value - offsets.get(key, 0.0) for key, value in action.items()})
            return {key: value + offsets.get(key, 0.0) for key, value in sent.items()}

    text = (model_dir / "scene_table.xml").read_text()
    assert 'pos="0 0 0"' in text
    scene = f"table_{height}.xml"
    (model_dir / scene).write_text(text.replace('pos="0 0 0"', f'pos="0 0 {height}"'))
    return Miscalibrated(control_hz=30, scene=scene, urdf=URDF, dest=model_dir)


@pytest.mark.sim
@pytest.mark.parametrize("height", [-0.0024, 0.0, 0.005])
def test_the_table_is_found_within_2_mm(model_dir, height):
    robot, seen = sim_with_table(model_dir, height), []
    spots = measure_table(robot, LIMITS, pace=False, report=seen.append)
    assert seen == spots
    assert len(spots) == 9
    for spot in spots:
        assert spot.height == pytest.approx(height, abs=2e-3)
    assert not robot.is_connected


@pytest.mark.sim
def test_a_joint_that_is_off_gives_uneven_spots(model_dir):
    spots = measure_table(sim_with_table(model_dir, 0.0, {"shoulder_lift": 0.026}), LIMITS, pace=False)
    assert unevenness(spots) > 2e-3
    assert table_height(spots) == max(spot.height for spot in spots)


@pytest.mark.sim
def test_a_missing_table_is_an_error_and_the_arm_stops_3_cm_below(model_dir):
    from so101.kinematics import ArmPoints

    arm, lowest = ArmPoints(), []
    robot = sim_with_table(model_dir, -1.0)
    send = robot.send_action

    def watched(action):
        lowest.append(arm.position_array({joint: action[f"{joint}.pos"] for joint in JOINTS})[:, 2].min())
        return send(action)

    robot.send_action = watched
    with pytest.raises(TableNotFoundError, match="No table"):
        measure_table(robot, LIMITS, pace=False)
    assert -0.03 - 1e-4 <= min(lowest) < -0.029
    assert not robot.is_connected


@pytest.mark.sim
def test_the_other_bounds_still_apply(model_dir):
    limits = replace(LIMITS, workspace=replace(LIMITS.workspace, r_max=0.3))
    spots = measure_table(sim_with_table(model_dir, 0.0), limits, pace=False)
    assert 0 < len(spots) < 9
    assert all(spot.x**2 + spot.y**2 < 0.3**2 for spot in spots)
