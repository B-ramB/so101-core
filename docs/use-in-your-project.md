# Use in your project

so101 is meant to be installed in other projects (RL, imitation learning, control), so they share the same setup,
units and safety layer. Your code gets the arm from `make_follower`: the same code runs in the sim and on the real
arm, with `SafeFollower` in between.

## Quick start

```bash
uv init --python 3.12 my-arm-project && cd my-arm-project
uv add "so101-core[sim] @ git+https://github.com/B-ramB/so101-core@v0.3.0"
uv run so101-fetch-urdfs      # the follower URDF + meshes in ./so101_config/urdf/ (the sim needs them)
uv run so101-setup            # real arm only: creates ./so101_config/
uv run python control.py
```

With `control.py`:

```python
import math
import time

from so101 import make_follower

with make_follower("sim") as arm:                    # "real" for the arm: uses so101_config/arm_config.json
    start = arm.get_observation()["wrist_flex.pos"]  # radians
    for step in range(150):                          # 5 s at 30 Hz
        arm.send_action({"wrist_flex.pos": start + 0.5 * math.sin(2 * math.pi * step / 60)})
        time.sleep(1 / 30)
```

A fuller version that prints what the safety layer clipped and takes `--real` is
[examples/joint_control.py](../examples/joint_control.py). Copy it into your project:

```bash
curl -O https://raw.githubusercontent.com/B-ramB/so101-core/v0.3.0/examples/joint_control.py
uv run python joint_control.py                  # sim, 5 s
uv run python joint_control.py --amplitude 2    # past the soft limit: the safety layer clips it
uv run python joint_control.py --real           # the real arm
```

**Python 3.12.** so101-core needs Python 3.12: lerobot does not import on newer versions yet. A plain `uv init`
picks the newest Python you have installed, and uv still installs so101-core into it, so the sim runs, but
`so101-setup` and the real arm fail with an `ImportError` from lerobot. Hence `--python 3.12`. In an existing project,
set `requires-python = ">=3.12,<3.13"` in its `pyproject.toml` and run `uv python pin 3.12`.

**URDFs.** The sim is generated from the follower URDF, so `so101-fetch-urdfs` comes before the first sim run.
Without it, `connect()` stops with `No URDF found at so101_config/urdf/so101_new_calib.urdf`. `so101-setup` offers
to fetch them as well. The safety checks use the same URDF; before it is fetched they fall back to a copy shipped in
the package, with a warning. To use your own URDF (e.g. longer links), see
[`so101-urdf`](setup.md#your-own-urdfs-so101-urdf).

## `make_follower`

```python
make_follower(kind="sim", *, safe=True, camera=False, viewer=False, control_hz=30, scene=None, workspace=None,
              joint_state=False)
```

It returns the follower, not connected yet. Use it as a context manager: `with` connects it, and on the way out
(also after Ctrl+C or an error) moves the arm to its rest pose before the torque goes off.

| Argument | |
|---|---|
| `kind` | `"sim"`: `SafeFollower(MujocoFollower(...))`. `"real"`: `SafeFollower(RealFollower(...))` from `so101_config/arm_config.json`; before `so101-setup` has run it exits with "Run `uv run so101-setup` first". Only the follower has to be connected, not the leader |
| `safe` | `False` returns the bare `MujocoFollower`, e.g. for RL training at full speed. Only for `"sim"`: `make_follower("real", safe=False)` raises a `ValueError` |
| `camera` | the wrist camera image in the observation as `"wrist"` |
| `viewer` | sim only: open the MuJoCo viewer. On macOS the viewer needs `mjpython`: `uv run mjpython control.py` |
| `control_hz` | how often you call `send_action`: pace your loop at this rate. Each call advances the sim by 1/`control_hz` s. On the real arm it is used to brake near the edge of the workspace, see [safety.md](safety.md#braking-near-the-edge) |
| `scene` | sim only: the scene file in `so101_config/mujoco/`, by default `scene_box.xml`; `"so101.xml"` is the arm alone. A scene of your own (a task's table and objects) goes in that folder and includes `so101.xml`, see [simulation.md](simulation.md) |
| `workspace` | narrow the workspace from `safety.json` for this task, e.g. `Workspace(z_min=0.05)` from `so101.safety`; it never widens it |
| `joint_state` | sim only: also report joint velocities (`"<joint>.vel"`, rad/s) and efforts (`"<joint>.effort"`, N·m) in the observation, e.g. for the plots in [visualization.md](visualization.md) |

What you get is a `so101.robot.Follower`: `get_observation()` returns `{"shoulder_pan.pos": ..., ..., "gripper.pos":
...}` in **model radians**, and `send_action()` takes the same keys; a partial action only moves the joints it names.
The `SafeFollower` also tells you what it changed: `arm.last_clipped` maps `"<joint>.pos"` to `(requested, sent)`,
and `arm.last_held` is True when the workspace changed the last command (the arm slides along its edge). See
[safety.md](safety.md).

## From the sim to the real arm

1. **Write and try it in the sim.** `make_follower("sim")` uses the same `safety.json` as the real arm, so the sim is
   only allowed what the real arm will be allowed. `viewer=True` shows it.
2. **Start from the observed pose, not from fixed values.** The sim starts in the home pose (every joint at 0 rad);
   the real arm starts wherever it is, usually folded in its rest pose.
3. **Set up the real arm** once in this project: `uv run so101-setup` with the follower (and leader) connected. It
   writes `arm_config.json`, calibrates and records the follower's rest pose.
4. **Switch to `"real"`**, e.g. with a `--real` flag as in the example. Start with small movements and keep a hand on
   the power switch. Tighten `joint_limits` and `workspace` in `so101_config/safety.json` for your task.

## Project config folder

All robot files live in `so101_config/` at the root of the project you run the commands in (the nearest folder with
a `pyproject.toml`; change with the `SO101_HOME` environment variable). There is one per project, shared by the sim and
the real arm:

```
so101_config/
├── urdf/               URDFs + meshes (so101-fetch-urdfs)
├── robots/<name>/      your own URDFs + meshes (so101-urdf import)
├── description.json    which URDFs are in use (so101-urdf use; optional, default: the stock ones)
├── calibration/        leader / follower calibration files
├── visualization.json  camera pose and joint offsets for the Rerun models
├── safety.json         soft joint limits, max step, workspace and rest pose for SafeFollower
├── placement_area.json where things are picked up and put down (so101-setup --table)
├── arm_config.json     ports, which calibration is used, camera
├── usb_configs/        dated port / camera detection results
└── mujoco/             MuJoCo model generated from the follower URDF
```

The folder is created with its own `.gitignore` (`*`), so none of these files are committed. Run your scripts from
inside the project, so they find the same folder. To reuse a calibration in another project, copy its
`calibration/` folder over and answer "yes" when `so101-setup` asks whether calibration files are present.

## Pinning and updating

Pin a release with its tag in the URL, as above (`@v0.3.0`); `uv.lock` then records the exact commit, so everyone on
the project gets the same so101-core. `@<commit>` pins a commit and `@main` follows the main branch.

To update, add it again with the new tag:

```bash
uv add "so101-core[sim] @ git+https://github.com/B-ramB/so101-core@v0.4.0"
```

On `@main`, `uv lock --upgrade-package so101-core && uv sync` pulls the latest commit. Your `so101_config/` is kept:
settings that are new in the package defaults are filled in from them, and the MuJoCo model is regenerated when the
package changed.

To work on so101-core and your project at the same time, install a local checkout as editable instead, so changes in
so101-core are picked up immediately:

```bash
uv add --editable ../so101-core --extra sim
```

## Writing control code

- Joint values are **model radians** everywhere: [units-and-joints.md](units-and-joints.md).
- `make_follower` wraps the follower in `SafeFollower`; what it does and does not protect against:
  [safety.md](safety.md).
- The sim model, the viewer and the options of `MujocoFollower`: [simulation.md](simulation.md).
