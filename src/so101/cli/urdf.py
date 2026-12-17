"""Choose the URDFs this project uses: the stock SO-101 ones (`so101-fetch-urdfs`) or your own.

Everything that needs the arm's geometry uses the URDFs in so101_config/description.json: the safety checks, the
MuJoCo model and the Rerun views. Your own follower URDF needs the SO-101 joints (shoulder_pan ... gripper, revolute
about their z axes, plus gripper_frame_joint); link lengths and meshes can differ, e.g. an arm with longer links.

Run with:
    uv run so101-urdf show                                   # the URDFs in use and whether they were checked
    uv run so101-urdf import my_arm.urdf --name long_arm     # copy a URDF + meshes in and switch to it
    uv run so101-urdf import my_arm.urdf --name long_arm --leader my_leader.urdf
    uv run so101-urdf use stock                              # switch back (or `use long_arm`)
    uv run --extra sim so101-urdf check                      # check the safety layer's arm points in MuJoCo
"""

import argparse
import sys
from pathlib import Path

from so101.description import RobotDescription
from so101.urdf import STOCK, import_robot, imported_robots, use_robot
from so101.utils.paths import DESCRIPTION_CONFIG_PATH, pretty

CHECK_COMMAND = "uv run --extra sim so101-urdf check"


def show() -> None:
    from so101.kinematics import load_arm

    description = RobotDescription.load()
    source = pretty(DESCRIPTION_CONFIG_PATH) if DESCRIPTION_CONFIG_PATH.exists() else "the package defaults"
    print(f"Robot description ({source}):")
    follower = description.follower_urdf
    kind = "stock" if description.is_stock else "custom"
    state = "" if follower.exists() else "  MISSING"
    print(f"  follower URDF  {pretty(follower)}  ({kind}){state}")
    leader = description.leader_urdf
    if leader is None:
        print("  leader URDF    none")
    else:
        print(f"  leader URDF    {pretty(leader)}{'' if leader.exists() else '  MISSING'}")
    points = "the packaged ones" if description.packaged_kinematics else pretty(description.kinematics)
    print(f"  arm points     {points}")
    try:
        urdf, fallback = description.safety_urdf()
        arm = load_arm(description.kinematics, urdf)
    except (FileNotFoundError, ValueError) as e:
        print(f"  safety checks  cannot run: {e}")
    else:
        if fallback:
            print(f"  safety checks  use the URDF shipped with so101 ({description.missing_hint()})")
        else:
            print(f"  safety checks  use {pretty(urdf)}")
        if arm.checked:
            print("  arm points     checked against this URDF")
        else:
            print(f"  arm points     NOT checked against this URDF: run `{CHECK_COMMAND}`")
    print(f"Robots: {', '.join([STOCK, *imported_robots()])}  (switch with `uv run so101-urdf use <name>`)")


def check() -> int:
    try:
        from so101.sim import check as checks
    except ImportError as e:
        sys.exit(f"`so101-urdf check` needs the sim extra ({e}). Run it as `{CHECK_COMMAND}`.")

    description = RobotDescription.load()
    print(f"Checking the arm points in {pretty(description.kinematics)} against {pretty(description.follower_urdf)}")
    try:
        arm, results = checks.run(description)
    except FileNotFoundError as e:
        sys.exit(str(e))
    for result in results:
        print(f"  {'ok  ' if result.ok else 'FAIL'}  {result.name}: {result.detail}")
    if not all(result.ok for result in results):
        print("Not recorded: fix the failures above and run the check again.")
        return 1
    written = checks.record(description, arm)
    if written is None:
        print("All checks passed; this URDF was already recorded as checked.")
    else:
        print(f"All checks passed; recorded this URDF as checked in {pretty(written)}.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show", help="the URDFs in use and whether the arm points were checked against them")
    importing = commands.add_parser("import", help="copy a follower URDF and its meshes in, and switch to it")
    importing.add_argument("urdf", type=Path, help="the follower URDF")
    importing.add_argument("--name", required=True, help="the robot's name: so101_config/robots/<name>/")
    importing.add_argument("--leader", type=Path, help="a leader URDF (default: keep the one in use)")
    importing.add_argument("--force", action="store_true", help="replace a robot with the same name")
    importing.add_argument("--no-use", action="store_true", help="only import, don't switch to it")
    using = commands.add_parser("use", help="switch to another robot")
    using.add_argument("name", help=f"{STOCK!r} or the name of an imported robot")
    commands.add_parser("check", help="check the arm points against the follower URDF in MuJoCo (needs --extra sim)")
    args = parser.parse_args()

    if args.command == "show":
        show()
    elif args.command == "import":
        try:
            description = import_robot(args.urdf, args.name, args.leader, args.force)
            print(f"Imported {pretty(description.follower_urdf)} with its meshes.")
            if not args.no_use:
                use_robot(args.name)
                print(f"Using {args.name!r} ({pretty(DESCRIPTION_CONFIG_PATH)}).")
        except ValueError as e:
            sys.exit(str(e))
        print(
            "Its arm points are the packaged ones, not checked against this URDF yet: the safety checks warn until "
            f"you run `{CHECK_COMMAND}`."
        )
    elif args.command == "use":
        try:
            description = use_robot(args.name)
        except ValueError as e:
            sys.exit(str(e))
        print(f"Using {args.name!r}: {pretty(description.follower_urdf)} ({pretty(DESCRIPTION_CONFIG_PATH)}).")
        if not description.follower_urdf.exists():
            print(f"Its follower URDF is missing. {description.missing_hint()}")
    elif args.command == "check":
        sys.exit(check())


if __name__ == "__main__":
    main()
