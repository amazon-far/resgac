"""Fixed, versioned sim-to-sim test scenarios.

A scenario is the complete operator script for one run: which inference entry
point to launch, with which model/motion/flags, and the timed sequence of
operator actions. Every run of a scenario sends the same commands at the same
times, so results are comparable across models and commits.

Versioning rule (same as the training recipes): never change what an existing
scenario commands the robot to do. Copy it to the next version (``walk_v1`` ->
``walk_v2``) and describe the change in its description, so old results stay
comparable. Recording-only steps (``Label``, ``StartRecording``) don't change the
commands and don't need a new version.

Standard library only (imported by run.py, which may run in any Python).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

# ----------------------------------------------------------------------
# Operator actions
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    """Name the phase that starts now (video overlay, plots, per-phase metrics)."""

    text: str


@dataclass(frozen=True)
class Wait:
    seconds: float


@dataclass(frozen=True)
class Deploy:
    """Sim: lower the gantry in 0.1 m steps (key 8) until the feet carry half
    the robot's weight, hold 1 s, release (key 9)."""


@dataclass(frozen=True)
class StartRecording:
    """Start video and data logging once the robot is stable on its feet (pelvis
    horizontal speed < 0.05 m/s and tilt < 10 deg for 0.5 s; at most 5 s wait).
    Before this, only a half-resolution setup.mp4 and the event timeline are kept."""


@dataclass(frozen=True)
class Key:
    """Inference: press a policy-terminal key."""

    key: str
    times: int = 1


@dataclass(frozen=True)
class Velocity:
    """Inference: reach this velocity command with w/s/a/d/q/e presses (0.1 per press)."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass(frozen=True)
class Height:
    """Inference: reach this pelvis height command with z/c presses (0.01 per press)."""

    height: float


@dataclass(frozen=True)
class Push:
    """Sim: constant world-frame force [N] at a wrist's centre of mass."""

    body: str  # "left", "right" or "both"
    force: tuple[float, float, float]
    duration: float


@dataclass(frozen=True)
class ForceSchedule:
    """Sim: start a fixed, repeating wrist-force schedule (world frame) that runs
    alongside the remaining steps until the run ends.

    ``pushes`` are (start_s, duration_s, (fx, fy, fz)) within one cycle of
    ``cycle_s`` seconds, applied to both wrists; time runs in sim time from the
    moment this step executes.
    """

    pushes: tuple[tuple[float, float, tuple[float, float, float]], ...]
    cycle_s: float


@dataclass(frozen=True)
class WaitMotionEnd:
    """Wait until the reference motion clip reaches its last frame."""

    timeout: float = 180.0


@dataclass(frozen=True)
class Stop:
    """Inference: press 'o' (stop policy, save eval log), then exit like Ctrl+C."""


# ----------------------------------------------------------------------
# Scenario
# ----------------------------------------------------------------------

DEFAULT_PRESET = "g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj"
HOLD_MOTION = "motions/arm_tracking_hold_ref_ground_heading.npz"


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    steps: tuple
    entry: str = "run_policy"
    preset: str | None = DEFAULT_PRESET
    model: str = ""  # given with --model
    motion: str = HOLD_MOTION
    entry_args: tuple[str, ...] = ()
    sim_args: tuple[str, ...] = ("simulator:mujoco", "robot:g1-29dof")
    timeout_s: float = 300.0
    tags: tuple[str, ...] = field(default_factory=tuple)


# The manual sim-to-sim procedure: Enter for stiff hold, lower with 8 until the
# feet touch, release with 9, wait a few seconds, press ] to start the policy.
# Recording starts after that, once the robot is stable on its feet.
DEPLOY_AND_START = (
    Label("stiff hold"),
    Wait(2.0),
    Label("gantry lowering"),
    Deploy(),
    Label("stiff hold on ground"),
    Wait(3.0),
    Label("policy on"),
    Key("]"),
    Wait(3.0),
    StartRecording(),
)


# Stepped wrist pushes v1: 2 s calm, then 10 N on both wrists along +x, -x, +y,
# -y and down (world frame), 4 s each with 2 s calm after each; 32 s cycle,
# repeated until the task ends. Within the training range (+-10 N per axis).
STEPPED_PUSHES_V1 = ForceSchedule(
    pushes=(
        (2.0, 4.0, (10.0, 0.0, 0.0)),
        (8.0, 4.0, (-10.0, 0.0, 0.0)),
        (14.0, 4.0, (0.0, 10.0, 0.0)),
        (20.0, 4.0, (0.0, -10.0, 0.0)),
        (26.0, 4.0, (0.0, 0.0, -10.0)),
    ),
    cycle_s=32.0,
)


def _with_force(base: Scenario, name: str) -> Scenario:
    """``base`` with STEPPED_PUSHES_V1 starting together with the task (right after the deploy prologue)."""
    n = len(DEPLOY_AND_START)
    assert base.steps[:n] == DEPLOY_AND_START
    return dataclasses.replace(
        base,
        name=name,
        description=f"{base.name} under stepped 10 N wrist pushes (world frame; +x, -x, +y, -y, down; 4 s on, 2 s off).",
        steps=(*DEPLOY_AND_START, STEPPED_PUSHES_V1, *base.steps[n:]),
    )


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario(
            name="stand_v1",
            description="Deploy, start the policy, hold the default arm pose for 15 s while standing.",
            steps=(*DEPLOY_AND_START, Label("hold arms"), Key("m"), Wait(15.0), Stop()),
        ),
        Scenario(
            name="arm_track_v1",
            description="Standing EE tracking of the standard 25 s arm reference (readme 'Normal Arm Trajectory Tracking').",
            motion="motions/arm_tracking_ref_ground_heading.npz",
            steps=(*DEPLOY_AND_START, Label("arm tracking"), Key("m"), WaitMotionEnd(), Wait(2.0), Stop()),
        ),
        Scenario(
            name="arm_step_v1",
            description="Standing EE step response: arm_tracking_ref_step (5 s hold, then a pose step every 2 s; "
            "3.5-36 cm and up to 122 deg).",
            motion="motions/arm_tracking_ref_step_ground_heading.npz",
            steps=(*DEPLOY_AND_START, Label("arm step response"), Key("m"), WaitMotionEnd(), Wait(2.0), Stop()),
        ),
        Scenario(
            name="walk_v1",
            description="Arms held at the default pose; forward, backward, lateral and turning commands with stops between.",
            steps=(
                *DEPLOY_AND_START,
                Label("hold arms"),
                Key("m"),
                Wait(2.0),
                Label("forward 0.3"),
                Velocity(vx=0.3),
                Wait(5.0),
                Label("stop"),
                Velocity(),
                Wait(3.0),
                Label("backward 0.2"),
                Velocity(vx=-0.2),
                Wait(4.0),
                Label("stop"),
                Velocity(),
                Wait(3.0),
                Label("left 0.2"),
                Velocity(vy=0.2),
                Wait(4.0),
                Label("stop"),
                Velocity(),
                Wait(2.0),
                Label("right 0.2"),
                Velocity(vy=-0.2),
                Wait(4.0),
                Label("stop"),
                Velocity(),
                Wait(2.0),
                Label("turn left 0.4"),
                Velocity(wz=0.4),
                Wait(4.0),
                Label("turn right 0.4"),
                Velocity(wz=-0.4),
                Wait(4.0),
                Label("stop"),
                Velocity(),
                Wait(3.0),
                Stop(),
            ),  # fmt: skip
        ),
        Scenario(
            name="push_v1",
            description="Standing with arms held; 10 N pushes on both wrists (+y, -y, +x, -x, down), 3 s each, 4 s recovery.",
            steps=(
                *DEPLOY_AND_START,
                Label("hold arms"),
                Key("m"),
                Wait(3.0),
                Label("push +y 10N"),
                Push("both", (0.0, 10.0, 0.0), 3.0),
                Wait(3.0),
                Label("recover"),
                Wait(4.0),
                Label("push -y 10N"),
                Push("both", (0.0, -10.0, 0.0), 3.0),
                Wait(3.0),
                Label("recover"),
                Wait(4.0),
                Label("push +x 10N"),
                Push("both", (10.0, 0.0, 0.0), 3.0),
                Wait(3.0),
                Label("recover"),
                Wait(4.0),
                Label("push -x 10N"),
                Push("both", (-10.0, 0.0, 0.0), 3.0),
                Wait(3.0),
                Label("recover"),
                Wait(4.0),
                Label("push down 10N"),
                Push("both", (0.0, 0.0, -10.0), 3.0),
                Wait(3.0),
                Label("recover"),
                Wait(4.0),
                Stop(),
            ),  # fmt: skip
        ),
    )
}

# Standing with the arms held for one full push cycle (32 s): the force test
# (arm and base response with nothing else moving), and its no-force reference.
SCENARIOS["hold_v1"] = Scenario(
    name="hold_v1",
    description="Standing, default arm hold for 33 s (one push cycle); no-force reference for hold_force_v1.",
    steps=(*DEPLOY_AND_START, Label("hold arms"), Key("m"), Wait(33.0), Stop()),
)

SCENARIOS.update(
    {
        s.name: s
        for s in (
            _with_force(SCENARIOS["hold_v1"], "hold_force_v1"),
            _with_force(SCENARIOS["arm_track_v1"], "arm_track_force_v1"),
            _with_force(SCENARIOS["arm_step_v1"], "arm_step_force_v1"),
            _with_force(SCENARIOS["walk_v1"], "walk_force_v1"),
        )
    }
)

# Named sets of scenarios, run back to back with one command.
SUITES: dict[str, tuple[str, ...]] = {
    # Verification that a trained policy works at all (see README, "Standard protocol").
    "baseline": ("arm_track_v1", "arm_step_v1", "walk_v1"),
    # Force test: standing arm hold with and without the stepped wrist pushes.
    "force": ("hold_v1", "hold_force_v1"),
    # The baseline tasks under the same pushes; compare against "baseline".
    "force_tasks": ("arm_track_force_v1", "arm_step_force_v1", "walk_force_v1"),
    "core": ("stand_v1", "arm_track_v1", "walk_v1", "push_v1"),
}
SUITES["all"] = SUITES["core"]
