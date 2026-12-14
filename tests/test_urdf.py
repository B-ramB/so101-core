"""so101.urdf: fetching the stock URDFs (`hf buckets sync`), importing your own and switching between them."""

import json
import re
import subprocess

import pytest

from so101 import urdf
from so101.description import RobotDescription, stock
from so101.urdf import DEFAULT_BUCKET, STOCK, fetch_urdfs, import_robot, imported_robots, urdfs_present, use_robot
from so101.utils.paths import (
    DESCRIPTION_CONFIG_PATH,
    FALLBACK_URDF,
    KINEMATICS_CONFIG_PATH,
    KINEMATICS_DEFAULTS_PATH,
    LEADER_URDF,
    ROBOTS_DIR,
)


@pytest.fixture
def hf(monkeypatch):
    """Replace the hf CLI and subprocess.run; returns the commands that would have run."""
    calls = []
    monkeypatch.setattr(urdf, "hf_executable", lambda: "/usr/bin/hf")
    monkeypatch.setattr(urdf.subprocess, "run", lambda cmd, check: calls.append((cmd, check)))
    monkeypatch.delenv("URDF_BUCKET", raising=False)
    return calls


def test_fetch_builds_the_sync_command(hf, tmp_path):
    dest = tmp_path / "urdf"
    fetch_urdfs(dest=dest)
    assert hf == [(["/usr/bin/hf", "buckets", "sync", DEFAULT_BUCKET, str(dest)], True)]
    assert dest.is_dir()


def test_bucket_from_the_environment(hf, tmp_path, monkeypatch):
    monkeypatch.setenv("URDF_BUCKET", "hf://buckets/env/bucket")
    fetch_urdfs(dest=tmp_path)
    assert hf[0][0][3] == "hf://buckets/env/bucket"


def test_bucket_argument_beats_the_environment(hf, tmp_path, monkeypatch):
    monkeypatch.setenv("URDF_BUCKET", "hf://buckets/env/bucket")
    fetch_urdfs("hf://buckets/arg/bucket", dest=tmp_path)
    assert hf[0][0][3] == "hf://buckets/arg/bucket"


def test_empty_environment_variable_uses_the_default(hf, tmp_path, monkeypatch):
    monkeypatch.setenv("URDF_BUCKET", "")
    fetch_urdfs(dest=tmp_path)
    assert hf[0][0][3] == DEFAULT_BUCKET


def test_hf_next_to_python_is_preferred(tmp_path, monkeypatch):
    (tmp_path / "hf").touch()
    monkeypatch.setattr(urdf.sys, "executable", str(tmp_path / "python"))
    assert urdf.hf_executable() == str(tmp_path / "hf")


def test_hf_from_path(tmp_path, monkeypatch):
    monkeypatch.setattr(urdf.sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(urdf.shutil, "which", lambda name: f"/opt/bin/{name}")
    assert urdf.hf_executable() == "/opt/bin/hf"


def test_hf_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(urdf.sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(urdf.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="hf"):
        urdf.hf_executable()


def test_urdfs_present_needs_both(tmp_path, monkeypatch):
    follower, leader = tmp_path / "follower.urdf", tmp_path / "leader.urdf"
    monkeypatch.setattr(urdf, "FOLLOWER_URDF", follower)
    monkeypatch.setattr(urdf, "LEADER_URDF", leader)
    follower.touch()
    assert not urdfs_present()
    leader.touch()
    assert urdfs_present()


def test_cli_turns_a_failed_sync_into_an_exit_message(monkeypatch):
    from so101.cli import fetch_urdfs as cli

    def fail(bucket):
        raise subprocess.CalledProcessError(1, ["hf"])

    monkeypatch.setattr(cli, "fetch_urdfs", fail)
    monkeypatch.setattr(cli.sys, "argv", ["so101-fetch-urdfs", "--bucket", "hf://buckets/x/y"])
    with pytest.raises(SystemExit, match="Fetching the URDFs failed"):
        cli.main()


# --- Your own URDFs: import_robot / use_robot ---


def make_source(folder, mesh_ref=lambda name: f"meshes/{name}"):
    """A copy of the packaged follower URDF in `folder`, its meshes referenced by `mesh_ref` and present as dummy
    files where a relative reference points."""
    folder.mkdir(parents=True, exist_ok=True)
    text = FALLBACK_URDF.read_text()
    names = sorted(set(re.findall(r'filename="assets/([^"]+)"', text)))
    for name in names:
        text = text.replace(f'filename="assets/{name}"', f'filename="{mesh_ref(name)}"')
    (folder / "arm.urdf").write_text(text)
    return folder / "arm.urdf", names


def write_meshes(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text(f"solid {name}\nendsolid\n")


def mesh_refs(urdf):
    return set(re.findall(r'<mesh filename="([^"]+)"', urdf.read_text()))


def test_import_copies_the_urdf_and_its_meshes(tmp_path):
    source, names = make_source(tmp_path / "src")
    write_meshes(tmp_path / "src" / "meshes", names)
    description = import_robot(source, "long_arm")
    folder = ROBOTS_DIR / "long_arm"
    assert description.follower_urdf == folder / "arm.urdf"
    assert mesh_refs(folder / "arm.urdf") == {f"meshes/{name}" for name in names}
    assert all((folder / "meshes" / name).is_file() for name in names)
    assert description.kinematics == folder / "kinematics.json"
    assert json.loads((folder / "kinematics.json").read_text())["checked"] is None
    assert description.leader_urdf == LEADER_URDF  # no --leader: keep the one in use
    assert RobotDescription.load(folder / "description.json") == description
    assert not DESCRIPTION_CONFIG_PATH.exists()  # importing does not switch


def test_import_resolves_package_urls(tmp_path):
    # the ROS layout: <package>/urdf/arm.urdf with package://<package>/meshes/...
    source, names = make_source(tmp_path / "my_arm" / "urdf", lambda name: f"package://my_arm/meshes/{name}")
    write_meshes(tmp_path / "my_arm" / "meshes", names)
    import_robot(source, "ros_arm")
    assert mesh_refs(ROBOTS_DIR / "ros_arm" / "arm.urdf") == {f"meshes/{name}" for name in names}


def test_import_names_the_missing_meshes_and_leaves_nothing(tmp_path):
    source, names = make_source(tmp_path / "src")
    write_meshes(tmp_path / "src" / "meshes", names[1:])
    with pytest.raises(ValueError, match=names[0]):
        import_robot(source, "broken")
    assert not (ROBOTS_DIR / "broken").exists()


def test_import_rejects_a_urdf_without_the_so101_joints(tmp_path):
    source, names = make_source(tmp_path / "src")
    write_meshes(tmp_path / "src" / "meshes", names)
    source.write_text(source.read_text().replace('name="wrist_flex"', 'name="wrist_pitch"'))
    with pytest.raises(ValueError, match="no joint 'wrist_flex'"):
        import_robot(source, "other")
    assert not (ROBOTS_DIR / "other").exists()


def test_import_refuses_a_taken_name_without_force(tmp_path):
    source, names = make_source(tmp_path / "src")
    write_meshes(tmp_path / "src" / "meshes", names)
    import_robot(source, "arm")
    with pytest.raises(ValueError, match="already exists"):
        import_robot(source, "arm")
    import_robot(source, "arm", force=True)


@pytest.mark.parametrize("name", ["stock", "", "../up", "a b"])
def test_import_rejects_bad_names(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid robot name"):
        import_robot(tmp_path / "arm.urdf", name)


def test_use_switches_between_imported_and_stock(tmp_path):
    source, names = make_source(tmp_path / "src")
    write_meshes(tmp_path / "src" / "meshes", names)
    import_robot(source, "long_arm")
    assert imported_robots() == ["long_arm"]
    use_robot("long_arm")
    assert RobotDescription.load().follower_urdf == ROBOTS_DIR / "long_arm" / "arm.urdf"
    use_robot(STOCK)
    assert RobotDescription.load() == stock()


def test_use_stock_keeps_your_checked_points():
    KINEMATICS_CONFIG_PATH.write_text(KINEMATICS_DEFAULTS_PATH.read_text())
    assert use_robot(STOCK).kinematics == KINEMATICS_CONFIG_PATH


def test_use_an_unknown_robot_raises():
    with pytest.raises(ValueError, match="known: stock"):
        use_robot("nope")
