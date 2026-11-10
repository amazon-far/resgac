# loco_arm_tracking_inference

Inference for the G1 loco-arm tracking policies, built on
[holosoma_inference](../holosoma_inference/README.md). The same code runs in
MuJoCo sim-to-sim and on the robot.

```bash
pip install -e src/loco_arm_tracking_inference    # after holosoma_inference (scripts/setup_inference.sh does both)
python -m loco_arm_tracking_inference.run_policy inference:<preset> \
    --task.model-path model.onnx --task.ref-motion-path motion.npz --task.interface lo
```

`run_policy` accepts holosoma_inference's own presets as well as the two below;
`--help` lists every option. Trained models for both presets are in `models/`
(`g1_loco_arm_tracking_v19_fixed.onnx`, `g1_loco_arm_tracking_v19.onnx`).

## Presets

| Preset | Policy class | Model |
|---|---|---|
| `g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj` | `LocoArmTrackingV19FixedPolicy` | `v19_fixed`, the released policy |
| `g1-29dof-loco-arm-tracking-v19-ground-heading-angj` | `LocoArmTrackingPostureACCHeightPolicy` | `v19`, kept for reference |

Both use the G1 PD gains the policies were trained with, hand targets in the
`ground_heading` frame (yaw-only, z from the ground) and the GAC controller with
the full floating-base Jacobian. The v19_fixed policy reads the actor term names
from the ONNX metadata and refuses a model whose observation layout does not
match. Each step it:

1. runs the GAC arm controller on the current hand targets,
2. builds the 204-D observation (terms in alphabetical order, as in training),
3. runs the ONNX actor: leg and waist actions are used directly, arm actions
   are clipped, scaled residuals on top of the GAC command,
4. sends joint position targets at 50 Hz.

## Useful task options

| Option | Effect |
|---|---|
| `--task.enable-lpf` | real-robot filters: joint-velocity observation LPF and torso action LPF |
| `--task.is-sim` | sim-only shortcuts (fixed pelvis height); refuses to start unless a simulator is publishing its state |
| `--task.sensor-noise` | inject the training observation noise (sim robustness checks) |
| `--task.enable-eval-logging` | save a per-tick `.npz` log of the robot state and the policy's EE targets to `--task.eval-log-dir` |
| `--task.pelvis-localization` | `auto` (default), `sim` or `none`: use the simulator's ground-truth pelvis pose when available |

## Reference motions

`motions/` holds the hand-target references used in sim-to-sim testing:

| File | Content |
|---|---|
| `arm_tracking_ref_ground_heading.npz` | smooth arm tracking |
| `arm_tracking_ref_step_ground_heading.npz` | step changes in the hand targets |
| `arm_tracking_hold_ref_ground_heading.npz` | a standing hold |
| `arm_tracking_infinity_ground_heading.npz` | infinity shape with both hands (3 loops); the README's demo |

`motions/generate_arm_motion.py` makes new ones (`--mode random | square |
infinity | conduct | hold`; `--help`).

## Layout

| Path | Contents |
|---|---|
| `policies/arm_tracking_base.py`, `policies/base/` | the arm-tracking policy base: frames, observation assembly, lifecycle, eval logging |
| `policies/arm_tracking_gac.py` | the GAC (geometric admittance) arm controller |
| `policies/loco_arm_tracking*.py` | the policy chain: locomotion, action history, height command, posture command (v19), raw action history (v19_fixed) |
| `policies/mixins/` | the per-feature mixins those classes combine |
| `config_values/` | the presets, task configs and observation layouts |
| `models/*.onnx` | the trained v19_fixed and v19 policies |
| `urdf/g1_29dof.urdf` | the URDF used for forward kinematics |
| `sim_localization.py` | subscriber for the simulator's ground-truth pelvis pose |
