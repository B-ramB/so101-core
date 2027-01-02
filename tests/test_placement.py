"""so101.placement: the placement area's corners, `contains`, and its file."""

import itertools
import json

import pytest

from so101.placement import PlacementArea
from so101.utils.paths import PLACEMENT_AREA_PATH

# Counterclockwise seen from above: wider far away (x) than close by.
CORNERS = ((0.18, -0.08, 0.001), (0.32, -0.15, 0.002), (0.32, 0.15, 0.003), (0.18, 0.08, 0.004))


def test_the_order_of_the_corners_does_not_matter():
    for corners in itertools.permutations(CORNERS):
        ordered = PlacementArea(corners).corners
        start = ordered.index(CORNERS[0])
        assert ordered[start:] + ordered[:start] == CORNERS


def test_contains():
    area = PlacementArea(CORNERS)
    assert area.contains(0.25, 0.0)
    assert area.contains(0.30, 0.13)
    assert area.contains(0.18, 0.0)  # on the edge
    assert not area.contains(0.19, 0.13)  # beside the slanted side, inside the bounding box
    assert not area.contains(0.33, 0.0)
    assert not area.contains(-0.25, 0.0)


@pytest.mark.parametrize(
    "corners",
    [
        CORNERS[:3],
        [corner[:2] for corner in CORNERS],
        (*CORNERS[:3], (0.18, float("nan"), 0.0)),
        (*CORNERS[:3], CORNERS[0]),
        (*CORNERS[:3], (0.19, -0.07, 0.0)),  # too close to the first
        (*CORNERS[:3], (0.29, 0.0, 0.0)),  # between the others: no four-sided area
    ],
)
def test_rejects_corners_that_are_no_area(corners):
    with pytest.raises(ValueError, match="corners"):
        PlacementArea(corners)


def test_save_and_load():
    area = PlacementArea(CORNERS)
    area.save()
    assert PlacementArea.load() == area
    assert set(json.loads(PLACEMENT_AREA_PATH.read_text())) == {"_help", "corners"}


def test_load_says_what_to_do_or_what_is_wrong(tmp_path):
    path = tmp_path / "placement_area.json"
    with pytest.raises(FileNotFoundError, match="so101-setup --table"):
        PlacementArea.load(path)
    for text in ("{", "{}", '{"corners": [[0, 0, 0]]}', '{"corners": "abcd"}'):
        path.write_text(text)
        with pytest.raises(ValueError, match="Invalid placement area in .*placement_area.json"):
            PlacementArea.load(path)
