"""so101.description: which URDFs are in use (so101_config/description.json on top of the package defaults)."""

import json

import pytest

from so101.description import RobotDescription, stock
from so101.utils.paths import (
    DESCRIPTION_CONFIG_PATH,
    FALLBACK_URDF,
    FOLLOWER_URDF,
    KINEMATICS_DEFAULTS_PATH,
    LEADER_URDF,
    SO101_HOME,
)


def test_without_a_file_it_is_the_stock_description():
    description = RobotDescription.load()
    assert description == stock()
    assert (description.follower_urdf, description.leader_urdf) == (FOLLOWER_URDF, LEADER_URDF)
    assert description.kinematics == KINEMATICS_DEFAULTS_PATH
    assert description.is_stock and description.packaged_kinematics
    assert not DESCRIPTION_CONFIG_PATH.exists()  # loading writes nothing


def test_the_file_overrides_the_defaults_relative_to_so101_home(tmp_path):
    DESCRIPTION_CONFIG_PATH.write_text(json.dumps({"follower_urdf": "robots/a/a.urdf", "leader_urdf": None}))
    description = RobotDescription.load()
    assert description.follower_urdf == SO101_HOME / "robots" / "a" / "a.urdf"
    assert description.leader_urdf is None
    assert description.kinematics == KINEMATICS_DEFAULTS_PATH  # not in the file: the default
    assert not description.is_stock


def test_absolute_paths_are_kept(tmp_path):
    DESCRIPTION_CONFIG_PATH.write_text(json.dumps({"follower_urdf": str(tmp_path / "x.urdf")}))
    assert RobotDescription.load().follower_urdf == tmp_path / "x.urdf"


def test_save_and_load_round_trip(tmp_path):
    description = RobotDescription(
        SO101_HOME / "robots" / "a" / "a.urdf", tmp_path / "leader.urdf", tmp_path / "k.json"
    )
    description.save()
    stored = json.loads(DESCRIPTION_CONFIG_PATH.read_text())
    assert stored["follower_urdf"] == "robots/a/a.urdf"  # inside so101_config: relative
    assert stored["leader_urdf"] == str(tmp_path / "leader.urdf")
    assert RobotDescription.load() == description


def test_the_packaged_points_are_saved_as_null():
    stock().save()
    assert json.loads(DESCRIPTION_CONFIG_PATH.read_text())["kinematics"] is None


@pytest.mark.parametrize("text", ["{not json", json.dumps({"follower_urdf": None})])
def test_an_invalid_file_raises_naming_it(text):
    DESCRIPTION_CONFIG_PATH.write_text(text)
    with pytest.raises(ValueError, match="description.json"):
        RobotDescription.load()


def test_safety_urdf_is_the_follower_when_it_exists(tmp_path):
    urdf = tmp_path / "a.urdf"
    urdf.write_text("<robot/>")
    assert RobotDescription(urdf, None, KINEMATICS_DEFAULTS_PATH).safety_urdf() == (urdf, False)


def test_safety_urdf_falls_back_to_the_packaged_copy_for_stock_only(tmp_path):
    assert stock().safety_urdf() == (FALLBACK_URDF, True)
    custom = RobotDescription(tmp_path / "missing.urdf", None, KINEMATICS_DEFAULTS_PATH)
    with pytest.raises(FileNotFoundError, match="so101-urdf"):
        custom.safety_urdf()
