# G1 Loco-Arm Tracking

Training and deployment code for whole-body loco-manipulation on the Unitree G1
(29 DoF): the robot walks on velocity commands while both hands track 6-D
end-effector targets and the trunk follows a commanded posture. The arms run a
task-space controller (GAC) and an RL policy adds residual actions for the
whole body. Policies are trained with FastSAC in IsaacSim and deployed through
the same inference code in MuJoCo (sim-to-sim) and on the robot.

This repository accompanies the paper below and is built on
[holosoma](https://github.com/amazon-far/holosoma).

## Contents

| Path | What it is |
|---|---|
| `src/holosoma` | holosoma's training framework with the loco-arm tracking task, its curriculum recipes and the FastSAC symmetry updates |
| `src/holosoma_inference` | holosoma's inference framework, unchanged |
| `src/loco_arm_tracking_inference` | the inference policies for this task, built on `holosoma_inference`, plus the bundled URDF and reference motions |
| `sim2sim/` | automated sim-to-sim tests: headless MuJoCo + the real inference stack, with videos, plots and reports ([README](sim2sim/README.md)) |
| `tools/` | generators for the arm-trajectory datasets the curriculum trains on, and the recipe config dump |
| `tests/` | config snapshot and symmetry-coverage tests |

## Policies

Two recipes are provided. Both use the same 204-D actor observation, network
and curriculum, and neither uses gravity compensation.

| Recipe | Inference preset | Notes |
|---|---|---|
| `v19_fixed` (recommended) | `g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj` | the action history is the raw previous two actions, a<sub>t-1</sub> and a<sub>t-2</sub> |
| `v19` | `g1-29dof-loco-arm-tracking-v19-ground-heading-angj` | the paper's observation layout. Its history slots hold the scaled a<sub>t-1</sub> and the raw a<sub>t-3</sub>; deployment feeds a<sub>t-2</sub> in the second slot, as for the paper's robot runs |

Both recipes train with paired symmetry updates: every actor update holds the
original samples together with their mirrors. The paper's v19 alternated one
all-original and one all-mirrored actor update per iteration, so a v19 trained
from this repository matches the paper's configuration but not its exact
updates.

### Pretrained models

In `src/loco_arm_tracking_inference/loco_arm_tracking_inference/models/`:

| File | Preset | Model |
|---|---|---|
| `g1_loco_arm_tracking_v19_fixed.onnx` | `g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj` | trained with this repository's `v19_fixed` recipe (seed 87, 200,453 iterations) |
| `g1_loco_arm_tracking_v19.onnx` | `g1-29dof-loco-arm-tracking-v19-ground-heading-angj` | the paper's policy (seed 87, 202,164 iterations), trained before the paired symmetry updates |

Sim-to-sim baseline with this repository's harness (`sim2sim/run.py baseline`),
mean end-effector position error, left / right hand:

| Scenario | v19 | v19_fixed |
|---|---|---|
| `arm_track_v1` (smooth arm tracking) | 13.8 / 11.3 mm | 13.9 / 11.2 mm |
| `arm_step_v1` (step targets) | 9.8 / 11.1 mm | 9.7 / 10.6 mm |
| `walk_v1` (walking, arms held) | 3.3 / 3.4 mm | 2.2 / 2.2 mm |

Step-response steady-state error in `arm_step_v1` (25 target steps per hand):
the mean error over the last 0.5 s before the next step, given as the median
over the steps, with the worst step in parentheses.

| Hand | Error | v19 | v19_fixed |
|---|---|---|---|
| Left | position | 2.6 mm (19.2) | 2.6 mm (22.3) |
| Left | rotation | 0.9° (3.2) | 0.6° (2.9) |
| Right | position | 3.0 mm (7.9) | 3.0 mm (4.7) |
| Right | rotation | 0.7° (1.7) | 0.6° (1.5) |

## Installation

Linux with an NVIDIA GPU for training; MuJoCo and inference also run on CPU.
Each script creates a conda env under `~/.holosoma_deps` (override the env name
with `CONDA_ENV_NAME`):

```bash
bash scripts/setup_isaacsim.sh    # hssim:       IsaacSim 5.1 + IsaacLab + holosoma (training)
bash scripts/setup_mujoco.sh      # hsmujoco:    MuJoCo + holosoma (sim-to-sim simulator)
bash scripts/setup_inference.sh   # hsinference: holosoma_inference + loco_arm_tracking_inference
```

Activate one with `source scripts/source_<isaacsim|mujoco|inference>_setup.sh`.

## 1. Generate the arm trajectories

The curriculum samples hand targets from three precomputed datasets (~7.2 GB
each, ~22 GB total), which are generated rather than distributed:

```bash
source scripts/source_isaacsim_setup.sh
bash tools/regenerate_trajectories.sh     # writes data/trajectories/*.pt
```

The script uses the generator settings the released policies were trained with
and documents them. Generation is seeded (`--seed`, default 0), so a
regenerated dataset is a fresh draw from the same distribution, not a copy of
the one we trained on. Expect at least one full dataset of host RAM on top of
the simulator.

## 2. Train

```bash
source scripts/source_isaacsim_setup.sh
python -m holosoma.train_recipe v19_fixed --seed 87                    # logs to Weights & Biases
python -m holosoma.train_recipe v19_fixed --seed 87 --logger disabled  # no W&B
python -m holosoma.train_recipe v19_fixed --describe                   # print each phase's settings, no training
```

A recipe runs six curriculum phases in sequence (A standing with fixed hand
targets, B standing with arm trajectories, C slow walking, DE walking with arm
tracking and reward annealing, F fine-tuning, Teleop on teleoperation-like
targets), each starting from the previous phase's checkpoint; A, B and C can end
early once episodes reach full length. Outputs go to
`logs/training_pipeline_lm_renew/<timestamp>/phase_<i>_<name>/`, and every
saved checkpoint is also exported as `model_<step>.onnx` for inference. A full
run takes about 18 hours on one 48 GB GPU (NVIDIA L40S).

Useful options: `--set PHASE:key=value` overrides a recipe quantity (the keys
are documented in `src/holosoma/holosoma/recipes/keys.py`), `--phases`,
`--iterations PHASE=N`, `--start-checkpoint` / `--start-phase` to resume, and
`--num-gpus N`. The recipes themselves are in
`src/holosoma/holosoma/recipes/catalog.py`.

## 3. Sim-to-sim in MuJoCo

Automated (recommended), from any Python 3.8+:

```bash
python sim2sim/run.py baseline --model src/loco_arm_tracking_inference/loco_arm_tracking_inference/models/g1_loco_arm_tracking_v19_fixed.onnx
```

For your own runs, pass the exported `logs/.../model_<step>.onnx` and its preset (`--preset`).

This runs arm tracking, step arm tracking and walking scenarios back to back
and writes a video, plots and a pass/fail report per scenario; see
[sim2sim/README.md](sim2sim/README.md), including the force-disturbance suites.

By hand, in two terminals:

```bash
# terminal 1: the simulator (the robot starts hanging from a gantry)
source scripts/source_mujoco_setup.sh
python src/holosoma/holosoma/run_sim.py simulator:mujoco robot:g1-29dof

# terminal 2: the policy
source scripts/source_inference_setup.sh
python -m loco_arm_tracking_inference.run_policy \
    inference:g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj \
    --task.model-path src/loco_arm_tracking_inference/loco_arm_tracking_inference/models/g1_loco_arm_tracking_v19_fixed.onnx \
    --task.ref-motion-path src/loco_arm_tracking_inference/loco_arm_tracking_inference/motions/arm_tracking_ref_ground_heading.npz \
    --task.interface lo
```

Press `Enter` in the policy terminal for the stiff hold; in the MuJoCo window
press `8` until the feet touch the ground and `9` to release the gantry; then
in the policy terminal press `]` to start the policy.

| Key (policy terminal) | Action |
|---|---|
| `]` / `o` | start / stop the policy |
| `m` | play the reference motion (hand targets) |
| `w` `s` / `a` `d` | forward / lateral velocity command |
| `q` `e` | yaw rate command |
| `z` `c` | raise / lower the base height command |

The bundled motions are a smooth arm-tracking reference, a step reference, a
standing hold and a figure-eight (below); `motions/generate_arm_motion.py`
makes new ones.

### Demo: figure-eight hand tracking

Both hands trace a figure-eight in front of the torso (24 cm wide, 12 cm tall,
three 6 s loops) while their orientation sweeps along with it (roll, pitch and
yaw, up to 25° by default; `--rot-amp-deg 0` for position only). The motion is
bundled as `motions/arm_tracking_infinity_ground_heading.npz`; regenerate or
vary it with:

```bash
cd src/loco_arm_tracking_inference/loco_arm_tracking_inference/motions
python generate_arm_motion.py --mode infinity --num-loops 3 \
    --output arm_tracking_infinity_ground_heading.npz    # --width, --height, --frames-per-loop, --rot-amp-deg
```

Run it automatically (video and report in `sim2sim_runs/`):

```bash
P=src/loco_arm_tracking_inference/loco_arm_tracking_inference
python sim2sim/run.py arm_track_v1 --model $P/models/g1_loco_arm_tracking_v19_fixed.onnx \
    --motion $P/motions/arm_tracking_infinity_ground_heading.npz
```

or by hand with the two-terminal commands above, passing it as
`--task.ref-motion-path` and pressing `m` once the policy is running; while
it plays, `w` `a` `s` `d` `q` `e` drive the walking. With v19_fixed in
sim-to-sim the mean end-effector error over the motion is 6.0 / 6.1 mm in
position and 2.6° / 2.5° in rotation (left / right hand).

## 4. Real robot

Use the same command with the robot's network interface instead of `lo`, and
turn on the deployment filters:

```bash
python -m loco_arm_tracking_inference.run_policy \
    inference:g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj \
    --task.model-path model.onnx --task.ref-motion-path motion.npz \
    --task.interface <eth> --task.enable-lpf
```

`--task.enable-lpf` low-pass filters the joint-velocity observation and the
torso actions, as in our hardware runs; add `--task.use-joystick` to drive with
the Unitree remote. Never pass `--task.is-sim` on the robot
(inference refuses to start with it unless a simulator is running). See
`src/holosoma_inference/README.md` for the robot setup and safety procedure,
and test every new policy in sim-to-sim first.

## Tests

```bash
source scripts/source_isaacsim_setup.sh
python -m pytest tests
```

`tests/test_recipe_snapshots.py` checks every recipe phase's resolved config
against `tools/snapshots/`; regenerate a snapshot with
`python tools/dump_resolved_config.py tools/snapshots/v19_fixed.txt v19_fixed`
after an intended change.

## Citation

```bibtex
@article{seo2026precise,
  title   = {Precise SE(3) End-Effector Tracking in Whole-Body Humanoid Control},
  author  = {Seo, Joohwan and Guo, Xiaofeng and Cao, Jinkun and Horowitz, Roberto
             and Duan, Rocky and Shi, Guanya and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.09479},
  year    = {2026}
}
```

## License

Apache-2.0; see [LICENSE](LICENSE). holosoma and the third-party components it
includes keep their notices in [NOTICE](NOTICE) and
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
