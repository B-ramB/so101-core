# SO-101 core

`so101` is an installable Python package to set up, calibrate, teleoperate, visualize and simulate the SO-101 leader
and follower arms, built on [lerobot](https://github.com/huggingface/lerobot), [Rerun](https://rerun.io) and
[MuJoCo](https://mujoco.org). Other projects (RL, imitation learning, simulation) install it to share the same setup,
units and safety layer.

| Command | What it does |
|---|---|
| `uv run so101-setup` | Detect ports and camera, calibrate the arms, record the follower's rest pose, write the config (offers to fetch the URDFs); `--rest-pose` records only the rest pose |
| `uv run so101-measure-table` | Tap the table with the follower to measure its height, and store it as `z_min` (`--sim` to try it in the MuJoCo sim) |
| `uv run so101-fetch-urdfs` | Download or update the SO-101 URDFs and meshes |
| `uv run so101-urdf` | Use your own URDFs: `show`, `import <urdf> --name <name>`, `use <name>\|stock`, `check` (needs `--extra sim`) |
| `uv run so101-view-urdf` | Show the URDF models in Rerun in the calibration mid stance, to align `visualization.json`, with the workspace from `safety.json` (no arm needed) |
| `uv run so101-teleop` | Teleoperate the follower with the leader, visualized in Rerun (`--no-rerun` to turn it off, `--sim` for the MuJoCo sim) |
| `uv run --extra sim so101-sim` | Open the follower in the MuJoCo viewer with a box to pick up |

## Install

In this repository:

```bash
uv sync                 # add --extra sim for MuJoCo
```

In another project (Python 3.12), with the sim:

```bash
uv init --python 3.12 my-arm-project && cd my-arm-project
uv add "so101-core[sim] @ git+https://github.com/B-ramB/so101-core@v0.3.0"
uv run so101-fetch-urdfs
```

Your control code then gets the arm from `make_follower`, the same code for the sim and the real arm, behind the
safety layer:

```python
from so101 import make_follower

with make_follower("sim") as arm:      # or "real": uses so101_config/arm_config.json
    obs = arm.get_observation()        # {"shoulder_pan.pos": ..., ..., "gripper.pos": ...} in radians
    arm.send_action({"wrist_flex.pos": 0.3})
```

See [docs/use-in-your-project.md](docs/use-in-your-project.md) for the whole workflow, the config folder, pinning and
updating, and [examples/joint_control.py](examples/joint_control.py) for a runnable example.

## Quick start

### Real arms

It is assumed that the robot is built and the motors are configured (`lerobot-setup-motors`).

```bash
uv sync
uv run so101-setup          # both arms powered and connected over USB
uv run so101-view-urdf      # optional: align the models with the real arm
uv run so101-teleop
```

`so101-teleop` takes these flags:

| Flag | Effect |
|---|---|
| `--hz 60` | Control loop frequency in Hz (default 30) |
| `--sim` | Drive the MuJoCo sim instead of the real follower; only the leader is needed (see [Simulation](#simulation)) |
| `--scene <file>` | Sim scene in `so101_config/mujoco` (with `--sim`, default `scene_box.xml`) |
| `--no-camera` | Don't open the wrist camera |
| `--no-urdf` | Don't draw the URDF models in Rerun (camera and joint plots only) |
| `--no-rerun` | No Rerun viewer window; the wrist camera is not opened either |

See [docs/setup.md](docs/setup.md#teleoperate-so101-teleop) for details.

### Simulation 

```bash
uv sync --extra sim                             # Install MuJoCo for simulation availability
uv run so101-fetch-urdfs                        
uv run --extra sim so101-sim                    # MuJoCo viewer with sliders per joint
uv run --extra sim so101-teleop --sim           # drive the sim with the real leader arm
```

## Documentation

See [docs/index.md](docs/index.md) for all pages:

- [Setup](docs/setup.md): setup, calibration, URDFs, serial port access, teleoperation
- [Visualization](docs/visualization.md): aligning the models, `visualization.json`
- [Units and joints](docs/units-and-joints.md): model radians and the joint mapping
- [Simulation](docs/simulation.md): the MuJoCo model and `--sim`
- [Safety](docs/safety.md): `SafeFollower` and what it does not protect against
- [Use in your project](docs/use-in-your-project.md): installing so101 in another project, `make_follower`, sim → real
- [Development](docs/development.md): tests, lint, CI
