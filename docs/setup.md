# Setup

It is assumed that the robot is built and the motors are configured (`lerobot-setup-motors`). All files below are
written to `so101_config/` in your project; see [use-in-your-project.md](use-in-your-project.md#project-config-folder).

## Set up the arms: `so101-setup`

```bash
uv run so101-setup
```

0. Offers to download the URDFs into `so101_config/urdf/` when they are missing (unless you use your own, see
   [`so101-urdf`](#your-own-urdfs-so101-urdf)).
1. Asks whether calibration files are already present in `so101_config/calibration/`.
   - **No**: both arms are calibrated after port detection.
   - **Yes**: you pick the existing leader and follower files and only the USB connections are set up.
     Use this after a reboot or after replugging the arms, when the ports may have changed.
2. Detects the port of each arm: you unplug and replug the leader, then the follower (as with `lerobot-find-port`).
   Without port access it runs `sudo chmod 666 <port>` (not needed in the `dialout` group, see
   [below](#serial-port-access-without-sudo)).
3. Detects the USB camera and lets you choose one (or skip). Ports and camera are saved to
   `so101_config/usb_configs/usb_ports_<YYYY-MM-DD>.json`. When you run the setup again on the same day, it offers
   to reuse that file and skips steps 2 and 3 (only the port access is checked again).
4. Calibrates the arms if needed, saved as `so101_config/calibration/leader_arm_<YYYY-MM-DD>.json` and
   `follower_arm_<YYYY-MM-DD>.json`. During calibration you hold each arm in the **middle of its range of motion**:
   this is the mid stance used by `so101-view-urdf`.
5. Writes the ports, calibration ids and camera to `so101_config/arm_config.json`.
6. Measures the **table**. You hold the arm, its torque turns off, and you rest the gripper on the table at the four
   corners of the area where you want to pick and place, and in its middle. Run only this step with
   `uv run so101-setup --table`, e.g. when the arm or the table moved. It asks before it stores each of the two results:
   - the height of the table, as `z_min` in `so101_config/safety.json`, so the fingertips touch the table gently. See
     [safety.md](safety.md#measuring-the-table);
   - the corners, in `so101_config/placement_area.json`. See [below](#the-placement-area).
7. Records the follower's **rest pose** into `so101_config/safety.json` → `rest_pose`: the pose `so101-teleop` moves
   the follower to before its torque goes off, so it doesn't drop. You hold the arm, its torque turns off, you fold
   it by hand onto its base and press Enter. Run only this step with `uv run so101-setup --rest-pose`.
   See [safety.md](safety.md#the-rest-pose-before-torque-off).
8. Offers to delete unused calibration and USB files, and prints the `so101-teleop` command to start teleoperating.

Steps 6 and 7 are offered (default yes) right after a new follower calibration; with existing calibration files they are
asked with default no.

<details>
<summary>Manual steps (reference)</summary>

From the Hugging Face [SO-101 documentation](https://huggingface.co/docs/lerobot/main/en/so101?example=Linux&calibrate_leader=Command#calibrate):

```bash
sudo chmod 666 /dev/ttyACM0 /dev/ttyACM1
uv run lerobot-find-port
uv run lerobot-find-cameras opencv

uv run lerobot-calibrate \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=leader_arm_<date> \
    --teleop.calibration_dir=so101_config/calibration

uv run lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=follower_arm_<date> \
    --robot.calibration_dir=so101_config/calibration
```
</details>

## The placement area

The part of the table where you pick things up and put them down: the four corners from `uv run so101-setup --table`.
**It is not a limit.** `SafeFollower` ignores it and the arm may move outside it; the
[workspace](safety.md#the-workspace-keeping-the-arm-off-the-table) in `safety.json` is what limits the arm. Use the area in your own code, e.g. to choose where an
object goes:

```python
from so101.placement import PlacementArea

area = PlacementArea.load()     # so101_config/placement_area.json
area.corners                    # four (x, y, z) in metres in the base frame, counterclockwise seen from above
area.contains(0.25, 0.05)       # is this x, y inside?
```

- **Any four-sided shape** works, and the order of the corners doesn't matter. Corners less than 3 cm apart, or one that
  lies between the others, are refused.
- **Reach.** By hand you can put the arm where it can't go by itself. It warns when a corner is outside your joint limits
  or workspace.
- **Lifting needs more reach than touching.** With the gripper within 23° of straight down, the stock arm reaches the
  table up to about 37 cm in front of the base's origin, but 10 cm above the table only from about 16 to 34 cm.

## Serial port access without sudo

The arms show up as serial ports (`/dev/ttyACM*`) that belong to the `dialout` group. If your user is not in that
group, `so101-setup` and `so101-teleop` run `sudo chmod 666 <port>` for you, which asks for your password and has
to be repeated after every replug or reboot. To avoid that, add yourself to the group once:

```bash
sudo usermod -aG dialout $USER
```

Then log out and back in (or reboot): group membership only applies to new sessions. `groups` should now list
`dialout`. Both ways work; the commands only fall back to `sudo chmod` when you have no access, and tell you when
you are in the group but still need to log in again.

## URDFs: `so101-fetch-urdfs`

```bash
uv run so101-fetch-urdfs
```

Syncs the SO-101 URDFs and meshes from the lerobot Hugging Face bucket into `so101_config/urdf/` (only changed files
are downloaded). Use `--bucket hf://buckets/<namespace>/<bucket>/<prefix>` or the `URDF_BUCKET` environment variable
for another source.

These are the URDFs everything uses by default: the safety checks, the MuJoCo sim and the Rerun views. Fetch them in
every project. Until you do, the safety checks fall back to a copy of the follower URDF shipped in the package
(`so101/defaults/so101.urdf`) and print a warning each time a program starts.

## Your own URDFs: `so101-urdf`

```bash
uv run so101-urdf show                                    # the URDFs in use and whether they were checked
uv run so101-urdf import my_arm.urdf --name long_arm      # copy a URDF + meshes in and switch to it
uv run --extra sim so101-urdf check                       # check the safety layer's arm points against it
uv run so101-urdf use stock                               # switch back (or `use long_arm`)
```

`so101_config/description.json` says which follower and leader URDF are in use; without it, it is the stock
SO-101 from `so101-fetch-urdfs`. `import` copies a follower URDF (and with `--leader` a leader URDF) into
`so101_config/robots/<name>/` with every mesh it references (relative paths, `package://` and `file://` URLs), and
switches to it (`--no-use` to only import). The follower URDF must have the SO-101 joints: `shoulder_pan`,
`shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` and `gripper`, each revolute about its z axis with a
`<limit>`, as a chain from `base_link`, plus the fixed `gripper_frame_joint`. Link lengths, meshes and joint ranges
can differ: an arm with longer links works, with the safety checks computing its points from its own URDF.

The safety layer's arm points (the elbow, the wrist and points around the gripper, see [safety.md](safety.md)) sit on
the links, and the gripper's points were measured on the stock gripper meshes. kinematics.json records the URDF they
were checked against. With any other URDF the points are still used, but the safety checks print a warning until
`uv run --extra sim so101-urdf check` passes. That command builds the MuJoCo model from the URDF and checks the
forward kinematics, that the gripper's points are on its meshes and that no part of the gripper sticks out more than 6
mm past them (and suggests offsets when that fails), that the base does not sit above z = 0, and that the joint limits
in `safety.json` lie inside the URDF's joint ranges. Then it records the URDF in your copy of the points
(`so101_config/robots/<name>/kinematics.json`, or `so101_config/kinematics.json` for the stock description). Edit that
copy to move a point or change its radius. A copy made with so101 0.3.0 or older has only five points: add the
`gripper_*` and `moving_jaw_*` points from `so101/defaults/kinematics.json` to it, or import the robot again with
`--force`.

## Teleoperate: `so101-teleop`

```bash
uv run so101-teleop
```

Reads `so101_config/arm_config.json`, lets the follower copy the leader, and opens the Rerun viewer with:

- the follower and leader models following the real arms (needs the URDFs, see
  [`so101-fetch-urdfs`](#urdfs-so101-fetch-urdfs))
- the wrist camera as a frustum on the follower gripper, with the live image projected into the 3D view
- the leader and follower joint positions as time series, in radians (the so101 standard, see
  [units-and-joints.md](units-and-joints.md))

Align the models with your arms first; see [visualization.md](visualization.md).

The follower is wrapped in `SafeFollower`: every target is clamped to the soft joint limits in
`so101_config/safety.json` and moves at most `max_step` per frame. See [safety.md](safety.md), also for what it does
not protect against.

| Option | Effect |
|---|---|
| `--hz 60` | Control loop frequency in Hz (default 30). |
| `--sim` | Drive the MuJoCo sim instead of the real follower; only the leader is needed. Needs the `sim` extra: `uv run --extra sim so101-teleop --sim`. See [simulation.md](simulation.md#teleoperate-the-sim-with-the-leader-arm). |
| `--no-camera` | Don't open the wrist camera. |
| `--no-urdf` | Don't draw the URDF models in Rerun (camera and joint plots only). |
| `--no-rerun` | Teleoperate without Rerun: no viewer window. The wrist camera is not opened either, since it is only used for the visualization. `visualization.json` is still read for the joint mapping. |

Stop with `Ctrl+C`: the follower first moves to its rest pose (from `safety.json`), then its torque goes off. Press
`Ctrl+C` again to skip the move. The same happens when teleop stops because of an error. If an arm was replugged and
its port changed, it tells you to run `so101-setup` again.
