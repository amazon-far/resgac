# Automated sim-to-sim testing

One command runs a full sim-to-sim test with no human in the loop: a fresh
headless MuJoCo sim plus the real inference pipeline, talking over Unitree DDS
exactly as in the manual two-terminal workflow. Each run follows a fixed,
versioned operator script and writes video, logs, plots and a report.

```bash
M=src/loco_arm_tracking_inference/loco_arm_tracking_inference/models
python sim2sim/run.py --list                                                   # scenarios and suites
python sim2sim/run.py arm_track_v1 --model $M/g1_loco_arm_tracking_v19_fixed.onnx   # one scenario, v19_fixed preset
python sim2sim/run.py baseline --model $M/g1_loco_arm_tracking_v19.onnx \
    --preset g1-29dof-loco-arm-tracking-v19-ground-heading-angj                    # a v19 model
python sim2sim/run.py walk_v1 --model model.onnx -- --task.sensor-noise         # extra args go to run_policy
```

Any Python 3.8+ runs `run.py` (standard library only). It launches the sim in
the `hsmujoco` conda env and inference in `hsinference` (override with
`SIM2SIM_SIM_ENV` / `SIM2SIM_INFERENCE_ENV`; conda is looked up under
`CONDA_ROOT`, default `~/.holosoma_deps/miniconda3`), with this repository's
`src/` packages first on `PYTHONPATH`. The default preset is
`g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj`. Exit code 0 means
every scenario passed.

## Standard protocol

- **Policies:** any trained policy, given by `--model` and its matching `--preset`.
- **Length:** whatever the scenario and its reference motion give; motions run in full.
- **Settings in sim:** no `--task.dof-vel-lpf` (a real-robot setting) and no sensor noise.
- **Baseline (`baseline` suite)** - verifies that a policy works: smooth arm tracking
  (`arm_track_v1`), step arm tracking (`arm_step_v1`, full step response) and
  walking (`walk_v1`). EEF errors are analysed with `eef_error_plot.py`
  (steady-state and overall position/rotation error) plus the step metrics.
- **Under force (`force_tasks` suite):** the same three tasks under stepped wrist
  pushes (`STEPPED_PUSHES_V1`: both wrists, 10 N world frame, 2 s calm then 4 s
  each along +x, -x, +y, -y and down with 2 s calm after each, 32 s cycle,
  repeated to the end of the task, starting with the task). Each policy is
  compared with its own `baseline` run (`plot_force_comparison.py`): per-task
  time series with push windows shaded, a summary chart and force / no-force
  ratios. The `force` suite is a standing arm hold without and with the same
  pushes (`hold_v1`, `hold_force_v1`).

```bash
python3 sim2sim/run.py baseline --model <onnx> --preset <preset> --tag <name> --out sim2sim_runs/<study>
python3 sim2sim/compare.py sim2sim_runs/<study>
# force analysis: run the force suite, then pair it with the baseline runs
python3 sim2sim/run.py force_tasks --model <onnx> --preset <preset> --tag <name> --out sim2sim_runs/<force_study>
~/.holosoma_deps/miniconda3/envs/hsmujoco/bin/python sim2sim/plot_force_comparison.py \
    --baseline sim2sim_runs/<study> --force sim2sim_runs/<force_study> --out sim2sim_runs/<force_study>/comparison
python3 sim2sim/summary_table.py sim2sim_runs/<force_study>/comparison --out sim2sim_runs/<force_study>/metrics
```

## What is real and what is automated

| Part | In the test |
|---|---|
| MuJoCo sim, Unitree bridge, physics at 2 kHz, wall-clock paced | holosoma's `run_simulation` from this repository, in the `hsmujoco` env |
| Inference entry point, preset, CLI flags, policy class, ONNX, DDS, 50 Hz loop, eval logger | the real `loco_arm_tracking_inference.run_policy`, unchanged |
| Pressing Enter, `]`, `m`, `w/a/s/d/q/e`, `z/c`, `o` | `policy.handle_keyboard_button(key)` - the function the keyboard listener calls |
| Gantry keys `8` (lower) and `9` (release) | the same gantry commands, issued by the sim harness |
| Restarting the sim between tests | every run starts a new sim process, so the robot always starts from the initial pose |

Deploy procedure (identical every run): stiff hold for 2 s; lower the gantry
0.1 m every 0.25 s until the band carries at most half the weight and the feet
at least 40 % for 0.5 s; hold 1 s; release; wait 3 s; press `]`; wait 3 s.

**Recording starts after that**, as soon as the robot is stable on its feet
(pelvis horizontal speed < 0.05 m/s and tilt < 10 deg for 0.5 s; if that takes
more than 5 s it starts anyway and the report warns). `video.mp4`, the stills,
`sim_truth.npz` and `inference_commands.npz` all begin there; the gantry and
stiff-hold part goes only to a half-resolution `setup.mp4`. Fall detection runs
from release on regardless.

## Output folder

`sim2sim_runs/<date>_<time>_<scenario>_<model>[_tag]/` (`sim2sim_runs/latest` points to the newest):

| File | Contents |
|---|---|
| `report.md` | verdict, reasons, key metrics, per-phase table |
| `video.mp4` | from the recording start: H.264, 30 fps, tracking camera, overlay with time, phase, pelvis state, pushes, fall |
| `setup.mp4` | half resolution, sim start until the recording start (gantry, stiff hold, policy start) |
| `plots.png` | pelvis height (truth vs leg-FK estimate), tilt, vx/vy/wz command vs actual, EE error, foot forces / gantry / push |
| `keyframes.png` | 16 stills: evenly spaced plus release, policy start, fall, stop |
| `summary.json` | everything in the report, machine-readable |
| `inference/eval_*.npz` | the inference eval log (same format as `--task.enable-eval-logging`) |
| `sim_truth.npz` | 50 Hz MuJoCo ground truth from the recording start: pelvis pose and velocity, joints, torques, foot forces, wrist poses, gantry and push forces |
| `inference_commands.npz` | 20 Hz policy state from the recording start: policy on, motion index, vx/vy/wz/height commands |
| `frames/` | 1 Hz stills from the recording start |
| `events.jsonl` | merged timeline of the orchestrator, sim and inference |
| `sim.log`, `inference.log` | raw process output |
| `config.json` | exact commands, model sha256, and the path, commit and dirty state of the code each process ran |

Compare runs side by side (one table per scenario, columns = runs, labelled by `--tag`):

```bash
python sim2sim/compare.py sim2sim_runs/<folder> --out comparison.md
```

Re-run the analysis on an existing folder with
`~/.holosoma_deps/miniconda3/envs/hsmujoco/bin/python sim2sim/analyze.py <folder>`.

## Verdict

FAIL if any of: the robot fell (pelvis below 0.45 m or tilt above 55 deg after
release), the run aborted (a process crashed or a step timed out), the policy
loop dropped below 45 Hz, the sim ran below 0.9x real time, no eval log was
saved, or a gantry force remained after release. Everything else is reported as
metrics: compare them across models rather than against fixed thresholds.

## Scenarios

Defined in `scenarios.py` as fixed step lists (`Label`, `Wait`, `Deploy`,
`StartRecording`, `Key`, `Velocity`, `Height`, `Push`, `WaitMotionEnd`, `Stop`).
**Never change what an existing scenario commands the robot to do**: copy it to
the next version (`walk_v1` -> `walk_v2`) and describe the change, so old
results stay comparable. To test a new policy, pass `--model`/`--preset` rather
than adding a scenario. The reference motions are the package's
`loco_arm_tracking_inference/motions/*.npz`.

## Keeping sim time honest

Inference runs on the wall clock at 50 Hz and the sim paces physics to the wall
clock, so if the sim falls behind real time the policy effectively runs fast in
sim time and the run is invalid (the report fails it below 0.9x). Check the
real-time factor in every report, compare policies within one session on one
machine, and keep the machine otherwise idle while a study runs (on laptops,
avoid power-saving profiles). Two harness measures help:

- ONNX Runtime runs single-threaded without spinning (`inference_driver.py`).
  Its default pool spins on every core between calls, which on a power-limited
  machine lowers every core's clock (we measured ~11 % with a large-input model,
  pushing the sim to 0.7x). Outputs are unchanged; only scheduling differs.
- The sim runs on the two fastest cores, its video encoder on the two slowest,
  inference on the rest (`cpu_affinity` in `config.json`; `SIM2SIM_NO_PIN=1`
  disables it).

## Limits

- One run at a time: the sim's DDS domain and ZMQ ports (5555, 5556, 5557) are
  shared. `run.py` refuses to start if another sim or inference process is
  running.
- The harness clears the gantry force on release. Headless, nothing else does
  (with the viewer open, its `sync()` clears it), so without the harness a
  headless run would keep the band force on the torso after release.
- `--task.is-sim` is off by default (pelvis height then comes from leg FK, as on
  the robot); `--is-sim` turns it on.

## Pelvis position in sim

The holosoma MuJoCo bridge publishes the true pelvis pose on ZMQ port 5557
(`holosoma/utils/sim_state.py`, about 200 Hz). Inference can use it as a
localization source (`--task.pelvis-localization sim`; the default `auto` uses
it when it is arriving): xy and yaw define the initialized frame and pelvis xy
is fed back every tick; height still comes from leg FK. The ground-heading
policies of this release do not need it.

Nothing publishes on 5557 on the real robot, so the source can never activate
there. The channel also guards `is_sim`: inference refuses to start with
`is_sim=True` unless it receives the sim's state within 2 s, so a forgotten
`--task.is-sim` on the robot fails at startup.
