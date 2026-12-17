"""URDFs and their meshes: the stock SO-101 ones in so101_config/urdf, downloaded from the lerobot Hugging Face
bucket (`so101-fetch-urdfs`), and your own in so101_config/robots/<name>, imported with `so101-urdf import`.

Which ones are in use is so101_config/description.json (`so101.description`).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from so101.description import RobotDescription, stock
from so101.utils.paths import (
    FOLLOWER_URDF,
    KINEMATICS_CONFIG_PATH,
    KINEMATICS_DEFAULTS_PATH,
    LEADER_URDF,
    ROBOTS_DIR,
    SO101_HOME,
    URDF_DIR,
    ensure_home,
    pretty,
)

STOCK = "stock"

DEFAULT_BUCKET = "hf://buckets/lerobot/robot-urdfs/so101"


def urdfs_present() -> bool:
    return FOLLOWER_URDF.exists() and LEADER_URDF.exists()


def hf_executable() -> str:
    """The `hf` CLI installed with huggingface-hub next to this Python, or the one on PATH."""
    local = Path(sys.executable).parent / "hf"
    if local.exists():
        return str(local)
    found = shutil.which("hf")
    if found is None:
        raise FileNotFoundError("The `hf` command (from huggingface-hub) was not found.")
    return found


def fetch_urdfs(bucket: str | None = None, dest: Path = URDF_DIR) -> None:
    """Sync the URDFs and meshes from the bucket into `dest` (only changed files are downloaded)."""
    bucket = bucket or os.environ.get("URDF_BUCKET") or DEFAULT_BUCKET
    ensure_home()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Syncing {bucket} -> {pretty(dest)}", flush=True)
    subprocess.run([hf_executable(), "buckets", "sync", bucket, str(dest)], check=True)


# --- Your own URDFs: `so101-urdf import` ---

MESH_FILENAME = re.compile(r'(<mesh\b[^>]*?\bfilename=")([^"]+)(")')
ROBOT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
ROBOT_DESCRIPTION = "description.json"
ROBOT_KINEMATICS = "kinematics.json"
MESHES = "meshes"


def resolve_mesh(filename: str, urdf_dir: Path) -> Path | None:
    """The file a URDF <mesh filename> points at, or None when it is not found.

    Relative paths are relative to the URDF's folder. `package://<package>/<path>` is looked up next to the URDF, one
    folder up (the usual urdf/ + meshes/ layout), and in a parent folder named <package>. `file://` and absolute paths
    are used as they are.
    """
    if filename.startswith("file://"):
        candidates = [Path(filename.removeprefix("file://"))]
    elif filename.startswith("package://"):
        package, _, rest = filename.removeprefix("package://").partition("/")
        candidates = [urdf_dir / rest, urdf_dir.parent / rest]
        candidates += [folder / rest for folder in (urdf_dir, *urdf_dir.parents) if folder.name == package]
    else:
        path = Path(filename)
        candidates = [path if path.is_absolute() else urdf_dir / path]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def copy_urdf(source: Path, dest_dir: Path, copied: dict[Path, str], name: str | None = None) -> Path:
    """Copy the URDF `source` into `dest_dir` (as `name`, default its own name) with every mesh it references.

    The meshes go into dest_dir/meshes/ and the URDF's <mesh filename>s are rewritten to point there; the rest of the
    file is copied unchanged. `copied` maps source mesh -> new relative path, so URDFs sharing meshes share the copies.
    ValueError naming every mesh that is not found.
    """
    missing = []

    def rewrite(match: re.Match) -> str:
        mesh = resolve_mesh(match.group(2), source.parent)
        if mesh is None:
            missing.append(match.group(2))
            return match.group(0)
        mesh = mesh.resolve()
        if mesh not in copied:
            relative, n = f"{MESHES}/{mesh.name}", 1
            while relative in copied.values():
                relative, n = f"{MESHES}/{mesh.stem}_{n}{mesh.suffix}", n + 1
            (dest_dir / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mesh, dest_dir / relative)
            copied[mesh] = relative
        return match.group(1) + copied[mesh] + match.group(3)

    text = MESH_FILENAME.sub(rewrite, source.read_text())
    if missing:
        raise ValueError(f"{pretty(source)}: mesh file(s) not found: {', '.join(sorted(set(missing)))}")
    target = dest_dir / (name or source.name)
    target.write_text(text)
    return target


def import_robot(
    follower: Path, name: str, leader: Path | None = None, force: bool = False, robots_dir: Path = ROBOTS_DIR
) -> RobotDescription:
    """Copy your follower URDF (and optionally a leader URDF) with their meshes into robots_dir/<name>/.

    The follower must have the SO-101 joints (`so101.kinematics.load_arm`). The folder also gets a copy of the
    packaged arm points (kinematics.json, not yet checked against this URDF) and a description.json naming the three
    files; activate it with `use_robot(name)`. Without a `leader` the leader of the description in use is kept.
    ValueError when the name is taken (unless `force`), a mesh is missing or the URDF does not fit.
    """
    from so101.kinematics import load_arm

    if not ROBOT_NAME.fullmatch(name) or name == STOCK:
        raise ValueError(f"Invalid robot name {name!r}: use letters, digits, '_', '.' and '-', and not {STOCK!r}.")
    for urdf in (follower, leader):
        if urdf is not None and not urdf.is_file():
            raise ValueError(f"No URDF at {pretty(urdf)}.")
    dest = robots_dir / name
    if dest.exists():
        if not force:
            raise ValueError(f"{pretty(dest)} already exists; pass --force to replace it.")
        shutil.rmtree(dest)
    if robots_dir.parent == SO101_HOME:
        ensure_home()
    dest.mkdir(parents=True)
    try:
        copied: dict[Path, str] = {}
        follower_copy = copy_urdf(follower, dest, copied)
        leader_copy = None
        if leader is not None:
            leader_name = leader.name if leader.name != follower_copy.name else f"leader_{leader.name}"
            leader_copy = copy_urdf(leader, dest, copied, leader_name)
        kinematics = json.loads(KINEMATICS_DEFAULTS_PATH.read_text())
        kinematics["checked"] = None
        (dest / ROBOT_KINEMATICS).write_text(json.dumps(kinematics, indent=4) + "\n")
        load_arm(dest / ROBOT_KINEMATICS, follower_copy)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    if leader_copy is None:
        leader_copy = RobotDescription.load().leader_urdf
    description = RobotDescription(follower_copy, leader_copy, dest / ROBOT_KINEMATICS)
    description.save(dest / ROBOT_DESCRIPTION)
    return description


def imported_robots(robots_dir: Path = ROBOTS_DIR) -> list[str]:
    """The names of the robots imported into robots_dir."""
    return sorted(p.parent.name for p in robots_dir.glob(f"*/{ROBOT_DESCRIPTION}"))


def use_robot(name: str, robots_dir: Path = ROBOTS_DIR) -> RobotDescription:
    """Make robot `name` (imported into robots_dir, or "stock") the one in use: write so101_config/description.json.

    "stock" uses your checked copy of the arm points (so101_config/kinematics.json, see `so101-urdf check`) when there
    is one, the packaged ones otherwise. ValueError for an unknown name.
    """
    if name == STOCK:
        description = stock()
        if KINEMATICS_CONFIG_PATH.exists():
            description = RobotDescription(description.follower_urdf, description.leader_urdf, KINEMATICS_CONFIG_PATH)
    else:
        path = robots_dir / name / ROBOT_DESCRIPTION
        if not path.exists():
            known = ", ".join([STOCK, *imported_robots(robots_dir)])
            raise ValueError(f"No robot {name!r} in {pretty(robots_dir)}; known: {known}.")
        description = RobotDescription.load(path)
    description.save()
    return description
