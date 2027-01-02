"""The placement area: the part of the table where things are picked up and put down.

`uv run so101-setup --table` measures it: you rest the gripper on the table at its four corners. They are stored in
so101_config/placement_area.json. It is information for your own code and tasks, e.g. where to put an object. It is not a
limit: `SafeFollower` ignores it, and the arm may move outside it. What limits the arm is the `workspace` in safety.json
(`so101.safety`).

    area = PlacementArea.load()
    area.contains(0.25, 0.05)   # x, y in metres in the base frame
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from so101.utils.paths import PLACEMENT_AREA_PATH, pretty

MIN_SIDE = 0.03  # m: corners closer together than this are a mistake
HELP = (
    "Where things are picked up and put down: the corners [x, y, z] in metres in the arm's base frame (x forward, "
    "y left, z up), measured on the table with `uv run so101-setup --table`. Not a limit for the arm: that is the "
    "workspace in safety.json."
)


@dataclass(frozen=True)
class PlacementArea:
    """corners: the four corners (x, y, z) on the table, in metres in the base frame.

    They can be given in any order, and are kept counterclockwise seen from above. Raises a ValueError when they are not
    the corners of a four-sided area.
    """

    corners: tuple[tuple[float, float, float], ...]

    def __post_init__(self):
        corners = np.array(self.corners, dtype=float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            raise ValueError(f"expected four corners [x, y, z] in metres, got {self.corners!r}")
        from_middle = corners[:, :2] - corners[:, :2].mean(axis=0)
        corners = corners[np.argsort(np.arctan2(from_middle[:, 1], from_middle[:, 0]))]
        sides = np.roll(corners, -1, axis=0)[:, :2] - corners[:, :2]
        following = np.roll(sides, -1, axis=0)
        turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
        if np.linalg.norm(sides, axis=1).min() < MIN_SIDE or turns.min() <= 0:
            raise ValueError(
                "the corners do not form a four-sided area: two are too close, or one lies between the others"
            )
        object.__setattr__(self, "corners", tuple(tuple(corner) for corner in corners.tolist()))

    def contains(self, x: float, y: float) -> bool:
        """Whether the point (x, y) in the base frame (m) is inside the area or on its edge."""
        corners = np.array(self.corners)[:, :2]
        sides = np.roll(corners, -1, axis=0) - corners
        return bool((sides[:, 0] * (y - corners[:, 1]) - sides[:, 1] * (x - corners[:, 0]) >= 0).all())

    def save(self, path: Path = PLACEMENT_AREA_PATH) -> None:
        corners = [[round(value, 4) for value in corner] for corner in self.corners]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"_help": HELP, "corners": corners}, indent=4) + "\n")

    @classmethod
    def load(cls, path: Path = PLACEMENT_AREA_PATH) -> "PlacementArea":
        """The stored area. Raises a FileNotFoundError when it was not measured yet, a ValueError when it is invalid."""
        if not path.exists():
            raise FileNotFoundError(f"No {pretty(path)} yet. Measure the area with `uv run so101-setup --table`.")
        try:
            return cls(json.loads(path.read_text())["corners"])
        except (ValueError, TypeError, KeyError) as e:
            raise ValueError(f"Invalid placement area in {pretty(path)}: {type(e).__name__}: {e}") from e
