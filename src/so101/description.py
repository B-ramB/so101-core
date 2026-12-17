"""The robot description: which URDFs this project uses (so101_config/description.json).

Everything that needs the arm's geometry reads it from here: the safety checks (`so101.kinematics`), the MuJoCo model
(`so101.sim.model`) and the Rerun views. The default is the stock SO-101, the URDFs that `uv run so101-fetch-urdfs`
downloads into so101_config/urdf/. `uv run so101-urdf import` adds your own URDF, e.g. an arm with the same joints but
longer links, and `uv run so101-urdf use` switches between them.

so101_config/description.json is optional: keys missing from it (or the whole file) come from the package defaults
(so101/defaults/description.json). Paths in it are relative to so101_config/, or absolute.

The safety checks need a follower URDF even before anything is fetched: for the stock description they then fall back
to the copy shipped in the package (so101/defaults/so101.urdf) and print a warning. Fetch the URDFs so the safety
checks use the same files as the sim and the views. A custom description has no fallback: its URDF must exist.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from so101.utils.paths import (
    DESCRIPTION_CONFIG_PATH,
    DESCRIPTION_DEFAULTS_PATH,
    FALLBACK_URDF,
    FOLLOWER_URDF,
    KINEMATICS_DEFAULTS_PATH,
    SO101_HOME,
    ensure_home,
    pretty,
)

KEYS = ("follower_urdf", "leader_urdf", "kinematics")


def warn(message: str) -> None:
    """A warning for the user: a plain print to stderr."""
    print(f"Warning: {message}", file=sys.stderr, flush=True)


def _resolve(value: str | None, home: Path) -> Path | None:
    return None if value is None else (home / Path(value).expanduser())


def _relative(path: Path, home: Path) -> str:
    """`path` as description.json stores it: relative to `home` when inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(home.resolve())) if path.is_relative_to(home.resolve()) else str(path)


def default_data() -> dict:
    data = json.loads(DESCRIPTION_DEFAULTS_PATH.read_text())
    return {key: data[key] for key in KEYS}


@dataclass(frozen=True)
class RobotDescription:
    """The URDFs and arm points in use. `kinematics` is the arm-points file (the packaged one by default)."""

    follower_urdf: Path
    leader_urdf: Path | None
    kinematics: Path

    @classmethod
    def load(cls, path: Path = DESCRIPTION_CONFIG_PATH, home: Path = SO101_HOME) -> "RobotDescription":
        """description.json at `path` on top of the package defaults; only the defaults when it does not exist."""
        data = default_data()
        if path.exists():
            try:
                user = json.loads(path.read_text())
            except ValueError as e:
                raise ValueError(f"Invalid robot description in {pretty(path)}: {e}") from e
            data.update({key: user[key] for key in KEYS if key in user})
        if not data["follower_urdf"]:
            raise ValueError(f"Invalid robot description in {pretty(path)}: follower_urdf is not set")
        return cls(
            follower_urdf=_resolve(data["follower_urdf"], home),
            leader_urdf=_resolve(data["leader_urdf"], home),
            kinematics=_resolve(data["kinematics"], home) or KINEMATICS_DEFAULTS_PATH,
        )

    @property
    def is_stock(self) -> bool:
        """True for the stock SO-101 follower URDF (so101_config/urdf/so101_new_calib.urdf)."""
        return self.follower_urdf.resolve() == FOLLOWER_URDF.resolve()

    @property
    def packaged_kinematics(self) -> bool:
        return self.kinematics.resolve() == KINEMATICS_DEFAULTS_PATH.resolve()

    def missing_hint(self) -> str:
        """What to do when the follower URDF is missing."""
        if self.is_stock:
            return "Fetch it with `uv run so101-fetch-urdfs`."
        return "Import it with `uv run so101-urdf import`, or switch back with `uv run so101-urdf use stock`."

    def safety_urdf(self) -> tuple[Path, bool]:
        """The follower URDF for the safety checks, and whether it is the packaged fallback.

        The follower URDF when it exists. When it does not: the packaged copy for the stock description (the caller
        warns, see `so101.kinematics.active_arm`), a FileNotFoundError for any other.
        """
        if self.follower_urdf.exists():
            return self.follower_urdf, False
        if self.is_stock:
            return FALLBACK_URDF, True
        raise FileNotFoundError(f"No follower URDF at {pretty(self.follower_urdf)}. {self.missing_hint()}")

    def to_data(self, home: Path = SO101_HOME) -> dict:
        """The description as description.json stores it (paths relative to `home` when inside it)."""
        return {
            "follower_urdf": _relative(self.follower_urdf, home),
            "leader_urdf": None if self.leader_urdf is None else _relative(self.leader_urdf, home),
            "kinematics": None if self.packaged_kinematics else _relative(self.kinematics, home),
        }

    def save(self, path: Path = DESCRIPTION_CONFIG_PATH, home: Path = SO101_HOME) -> None:
        """Write this description to `path` (so101_config/description.json by default)."""
        if path.parent == SO101_HOME:
            ensure_home()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_data(home), indent=4) + "\n")


def stock(home: Path = SO101_HOME) -> RobotDescription:
    """The default description: the stock SO-101 URDFs from `so101-fetch-urdfs` and the packaged arm points."""
    data = default_data()
    return RobotDescription(
        _resolve(data["follower_urdf"], home), _resolve(data["leader_urdf"], home), KINEMATICS_DEFAULTS_PATH
    )
