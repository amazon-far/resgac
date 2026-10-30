"""Inference presets for the loco-arm tracking policies (v19, v19_fixed).

Run with ``python -m loco_arm_tracking_inference.run_policy inference:<preset>``.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_values import robot

from loco_arm_tracking_inference.config_values import observation, task

# fmt: off

# G1 29-DoF with the PD gains and stiff-startup pose the policies were trained
# and deployed with.
_g1_29dof_loco_arm_tracking_robot = replace(
    robot.g1_29dof,
    motor_kp=(
        40.1792, 99.0984, 40.1792, 99.0984, 28.5012, 28.5012,  # left leg
        40.1792, 99.0984, 40.1792, 99.0984, 28.5012, 28.5012,  # right leg
        40.1792, 28.5012, 28.5012,                              # waist
        14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 16.7783, 16.7783,  # left arm
        14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 16.7783, 16.7783,  # right arm
    ),
    motor_kd=(
        2.5579, 6.3088, 2.5579, 6.3088, 1.8144, 1.8144,  # left leg
        2.5579, 6.3088, 2.5579, 6.3088, 1.8144, 1.8144,  # right leg
        2.5579, 1.8144, 1.8144,                            # waist
        0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 1.0681, 1.0681,  # left arm
        0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 1.0681, 1.0681,  # right arm
    ),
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

# v19: the paper's policy.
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
