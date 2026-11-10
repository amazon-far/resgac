"""Inference presets for the loco-arm tracking policies (v19, v19_fixed).

Run with ``python -m loco_arm_tracking_inference.run_policy inference:<preset>``.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_values import robot

from loco_arm_tracking_inference.config_values import observation, task

# PD gains per motor type: holosoma's G1 training values
# (src/holosoma/holosoma/config_values/robot.py, STIFFNESS_* / DAMPING_*),
# rounded to 4 decimals as deployed.
_MOTOR_KP = {"4010": 16.778327481, "5020": 14.250623098, "2x5020": 28.501246196,
             "7520_14": 40.179238471, "7520_22": 99.098427777}
_MOTOR_KD = {"4010": 1.068141502, "5020": 0.907222843, "2x5020": 1.814445687,
             "7520_14": 2.557889765, "7520_22": 6.308801854}
_LEG = ("7520_14", "7520_22", "7520_14", "7520_22", "2x5020", "2x5020")  # hip pitch/roll/yaw, knee, ankle pitch/roll
_WAIST = ("7520_14", "2x5020", "2x5020")  # yaw, roll, pitch
_ARM = ("5020",) * 5 + ("4010",) * 2  # shoulder pitch/roll/yaw, elbow, wrist roll; wrist pitch/yaw
_G1_MOTORS = _LEG + _LEG + _WAIST + _ARM + _ARM  # MuJoCo joint order

# fmt: off

# G1 29-DoF with the PD gains and stiff-startup pose the policies were trained
# and deployed with.
_g1_29dof_loco_arm_tracking_robot = replace(
    robot.g1_29dof,
    motor_kp=tuple(round(_MOTOR_KP[m], 4) for m in _G1_MOTORS),
    motor_kd=tuple(round(_MOTOR_KD[m], 4) for m in _G1_MOTORS),
    stiff_startup_pos=(
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,   # left leg
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,   # right leg
        0.0, 0.0, 0.0,                            # waist
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,       # left arm
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,      # right arm
    ),
    stiff_startup_kp=(
        350.0, 200.0, 200.0, 300.0, 300.0, 150.0,
        350.0, 200.0, 200.0, 300.0, 300.0, 150.0,
        200.0, 200.0, 200.0,
        40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0,
        40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0,
    ),
    stiff_startup_kd=(
        5.0, 5.0, 5.0, 10.0, 5.0, 5.0,
        5.0, 5.0, 5.0, 10.0, 5.0, 5.0,
        5.0, 5.0, 5.0,
        3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
        3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    ),
)
# fmt: on

# v19: kept for reference.
g1_29dof_loco_arm_tracking_v19_ground_heading_angj = InferenceConfig(
    robot=_g1_29dof_loco_arm_tracking_robot,
    observation=observation.loco_arm_tracking_posture,
    task=task.loco_arm_tracking_posture_ground_heading_angj,
)

# v19_fixed: v19 with the raw a_{T-1}/a_{T-2} action history (recommended).
g1_29dof_loco_arm_tracking_v19_fixed_ground_heading_angj = InferenceConfig(
    robot=_g1_29dof_loco_arm_tracking_robot,
    observation=observation.loco_arm_tracking_v19_fixed,
    task=task.loco_arm_tracking_v19_fixed_ground_heading_angj,
)

DEFAULTS = {
    "g1-29dof-loco-arm-tracking-v19-ground-heading-angj": g1_29dof_loco_arm_tracking_v19_ground_heading_angj,
    "g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj": g1_29dof_loco_arm_tracking_v19_fixed_ground_heading_angj,
}
