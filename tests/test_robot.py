"""so101.make_follower: the sim or the real arm, behind SafeFollower. And examples/joint_control.py in the sim."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from so101 import make_follower
from so101.safety import SafeFollower, Workspace
from so101.utils.paths import CONFIG_DIR_NAME, find_project_root

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "joint_control.py"
URDF_DIR = find_project_root() / CONFIG_DIR_NAME / "urdf"


def test_real_without_setup_asks_for_setup():
    with pytest.raises(SystemExit, match="arm_config.json not found. Run `uv run so101-setup` first."):
        make_follower("real")


def test_real_without_safety_layer_is_refused():
    with pytest.raises(ValueError, match="safe=False"):
        make_follower("real", safe=False)


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        (("mujoco",), {}, '"sim" or "real"'),
        (("real",), {"viewer": True}, "only for the sim"),
        (("real",), {"scene": "so101.xml"}, "only for the sim"),
        (("real",), {"joint_state": True}, "only for the sim"),
        (("sim",), {"safe": False, "workspace": Workspace(z_min=0.05)}, "needs safe=True"),
    ],
)
def test_invalid_arguments(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_follower(*args, **kwargs)


def test_real_needs_only_the_follower(monkeypatch):
    """The real follower is created on its own: only its port and calibration are checked, no leader."""
    import so101.config
    import so101.hardware.devices

    requested_roles, devices = [], []
    config = {"follower": {"port": "/dev/tty_follower", "id": "follower_test"}}

    def fake_device(cfg, use_camera, calibration):
        devices.append((cfg, use_camera, calibration()))
        return object(), None

    monkeypatch.setattr(so101.config, "load_config", lambda roles: requested_roles.append(roles) or config)
    monkeypatch.setattr(so101.hardware.devices, "make_follower_device", fake_device)

    arm = make_follower("real", camera=True, workspace=Workspace(z_min=0.05), control_hz=60)

    assert requested_roles == [("follower",)]
    assert isinstance(arm, SafeFollower)
    assert arm.limits.workspace.z_min == 0.05
    assert arm._slider.brake == arm.limits.workspace_limit.brake > 0
    assert arm.control_hz == 60
    (cfg, use_camera, _calibration), = devices
    assert cfg is config and use_camera


@pytest.fixture
def mujoco_follower():
    pytest.importorskip("mujoco")
    from so101.sim.follower import MujocoFollower

    return MujocoFollower


@pytest.mark.sim
def test_sim_is_wrapped_in_safe_follower(mujoco_follower):
    arm = make_follower("sim", control_hz=50)
    assert isinstance(arm, SafeFollower)
    assert isinstance(arm.robot, mujoco_follower)
    assert arm.robot.control_hz == arm.control_hz == 50
    assert arm._slider.brake > 0
    assert not arm.is_connected  # connected by `with`


@pytest.mark.sim
def test_sim_scene(mujoco_follower):
    from so101.sim.model import DEFAULT_SCENE

    assert make_follower("sim").robot.scene == DEFAULT_SCENE
    assert make_follower("sim", scene="so101.xml").robot.scene == "so101.xml"
    assert make_follower("sim", safe=False, scene="so101.xml").scene == "so101.xml"


@pytest.mark.sim
def test_sim_joint_state(mujoco_follower):
    assert not make_follower("sim").robot.joint_state
    assert make_follower("sim", joint_state=True).robot.joint_state


@pytest.mark.sim
def test_sim_without_safety_layer(mujoco_follower):
    assert isinstance(make_follower("sim", safe=False), mujoco_follower)


@pytest.mark.sim
def test_example_runs_headless_for_one_second(mujoco_follower, tmp_path):
    if not (URDF_DIR / "so101_new_calib.urdf").exists():
        pytest.skip(f"no URDF in {URDF_DIR}; run `uv run so101-fetch-urdfs`")
    home = tmp_path / CONFIG_DIR_NAME  # a fresh so101_config/ with only the URDFs, as in a new project
    home.mkdir()
    (home / "urdf").symlink_to(URDF_DIR, target_is_directory=True)

    result = subprocess.run(
        [sys.executable, str(EXAMPLE), "--seconds", "1"],
        check=False,
        env=os.environ | {"SO101_HOME": str(home)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Current pose (rad):" in result.stdout
    assert "The safety layer limited 0 of 30 commands." in result.stdout
