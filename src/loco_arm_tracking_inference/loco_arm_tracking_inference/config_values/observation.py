"""Observation configurations for the loco-arm tracking policies (v19, v19_fixed)."""

from __future__ import annotations

from holosoma_inference.config.config_types.observation import ObservationConfig

# The v19 layout is built in the order the training configs grew: the GAC
# loco-arm terms (168-D), + prev_prev_action (ACC, 197-D), + base_height_command
# (198-D), + the trunk posture commands (v19, 204-D). Terms are alphabetical,
# matching the training-side concatenation.
# =============================================================================
# Loco-arm tracking (GAC), 168-D
# =============================================================================
loco_arm_tracking = ObservationConfig(
    obs_dict={
        "actor_obs": [
            "arm_command",
            "base_ang_vel",
            "command_ang_vel",
            "command_lin_vel",
            "controller_arm_joint_command",
            "cos_phase",
            "dof_pos_relative",
            "dof_vel",
            "ee_body_twist",
            "ee_error_pose",
            "ee_error_pose_tanh",
            "last_residual_policy_action",
            "projected_gravity",
            "sin_phase",
        ]
    },
    obs_dims={
        "arm_command": 18,
        "base_ang_vel": 3,
        "command_ang_vel": 1,
        "command_lin_vel": 2,
        "controller_arm_joint_command": 14,
        "cos_phase": 2,
        "dof_pos_relative": 29,
        "dof_vel": 29,
        "ee_body_twist": 12,
        "ee_error_pose": 18,
        "ee_error_pose_tanh": 6,
        "last_residual_policy_action": 29,
        "projected_gravity": 3,
        "sin_phase": 2,
    },
    obs_scales={
        "arm_command": 1.0,
        "base_ang_vel": 0.25,
        "command_ang_vel": 1.0,
        "command_lin_vel": 1.0,
        "controller_arm_joint_command": 1.0,
        "cos_phase": 1.0,
        "dof_pos_relative": 1.0,
        "dof_vel": 0.05,
        "ee_body_twist": 0.05,
        "ee_error_pose": 1.0,
        "ee_error_pose_tanh": 1.0,
        "last_residual_policy_action": 1.0,
        "projected_gravity": 1.0,
        "sin_phase": 1.0,
    },
    history_length_dict={"actor_obs": 1},
)


# + prev_prev_action(29): 197-D
loco_arm_tracking_acc = ObservationConfig(
    obs_dict={
        "actor_obs": [
            "arm_command",
            "base_ang_vel",
            "command_ang_vel",
            "command_lin_vel",
            "controller_arm_joint_command",
            "cos_phase",
            "dof_pos_relative",
            "dof_vel",
            "ee_body_twist",
            "ee_error_pose",
            "ee_error_pose_tanh",
            "last_residual_policy_action",
            "prev_prev_action",
            "projected_gravity",
            "sin_phase",
        ]
    },
    obs_dims={
        "arm_command": 18,
        "base_ang_vel": 3,
        "command_ang_vel": 1,
        "command_lin_vel": 2,
        "controller_arm_joint_command": 14,
        "cos_phase": 2,
        "dof_pos_relative": 29,
        "dof_vel": 29,
        "ee_body_twist": 12,
        "ee_error_pose": 18,
        "ee_error_pose_tanh": 6,
        "last_residual_policy_action": 29,
        "prev_prev_action": 29,
        "projected_gravity": 3,
        "sin_phase": 2,
    },
    obs_scales={
        "arm_command": 1.0,
        "base_ang_vel": 0.25,
        "command_ang_vel": 1.0,
        "command_lin_vel": 1.0,
        "controller_arm_joint_command": 1.0,
        "cos_phase": 1.0,
        "dof_pos_relative": 1.0,
        "dof_vel": 0.05,
        "ee_body_twist": 0.05,
        "ee_error_pose": 1.0,
        "ee_error_pose_tanh": 1.0,
        "last_residual_policy_action": 1.0,
        "prev_prev_action": 1.0,
        "projected_gravity": 1.0,
        "sin_phase": 1.0,
    },
    history_length_dict={"actor_obs": 1},
)


# + base_height_command(1): 198-D
loco_arm_tracking_acc_height = ObservationConfig(
    obs_dict={
        "actor_obs": [
            "arm_command",
            "base_ang_vel",
            "base_height_command",
            "command_ang_vel",
            "command_lin_vel",
            "controller_arm_joint_command",
            "cos_phase",
            "dof_pos_relative",
            "dof_vel",
            "ee_body_twist",
            "ee_error_pose",
            "ee_error_pose_tanh",
            "last_residual_policy_action",
            "prev_prev_action",
            "projected_gravity",
            "sin_phase",
        ]
    },
    obs_dims={
        "arm_command": 18,
        "base_ang_vel": 3,
        "base_height_command": 1,
        "command_ang_vel": 1,
        "command_lin_vel": 2,
        "controller_arm_joint_command": 14,
        "cos_phase": 2,
        "dof_pos_relative": 29,
        "dof_vel": 29,
        "ee_body_twist": 12,
        "ee_error_pose": 18,
        "ee_error_pose_tanh": 6,
        "last_residual_policy_action": 29,
        "prev_prev_action": 29,
        "projected_gravity": 3,
        "sin_phase": 2,
    },
    obs_scales={
        "arm_command": 1.0,
        "base_ang_vel": 0.25,
        "base_height_command": 1.0,
        "command_ang_vel": 1.0,
        "command_lin_vel": 1.0,
        "controller_arm_joint_command": 1.0,
        "cos_phase": 1.0,
        "dof_pos_relative": 1.0,
        "dof_vel": 0.05,
        "ee_body_twist": 0.05,
        "ee_error_pose": 1.0,
        "ee_error_pose_tanh": 1.0,
        "last_residual_policy_action": 1.0,
        "prev_prev_action": 1.0,
        "projected_gravity": 1.0,
        "sin_phase": 1.0,
    },
    history_length_dict={"actor_obs": 1},
)


# =============================================================================
# v19: + pelvis_gravity_command(3) and torso_gravity_command(3), 204-D
# =============================================================================
# Built by LocoArmTrackingPostureACCHeightPolicy; this config is descriptive.
_POSTURE_TERMS = {"pelvis_gravity_command": 3, "torso_gravity_command": 3}


loco_arm_tracking_posture = ObservationConfig(
    obs_dict={"actor_obs": sorted([*loco_arm_tracking_acc_height.obs_dict["actor_obs"], *_POSTURE_TERMS])},
    obs_dims={**loco_arm_tracking_acc_height.obs_dims, **_POSTURE_TERMS},
    obs_scales={**loco_arm_tracking_acc_height.obs_scales, **{k: 1.0 for k in _POSTURE_TERMS}},
    history_length_dict={"actor_obs": 1},
)


# =============================================================================
# v19_fixed: v19 with the raw a_{T-1} / a_{T-2} history, no gravity (204-D)
# =============================================================================
# last_residual_policy_action / prev_prev_action -> the raw policy actions
# a_{T-1} / a_{T-2}, in the same slots. Built by LocoArmTrackingV19FixedPolicy;
# this config is descriptive.
_V19_FIXED_TERMS = {
    **{k: v for k, v in loco_arm_tracking_posture.obs_dims.items()
       if k not in ("last_residual_policy_action", "prev_prev_action")},
    "last_raw_action": 29,
    "prev_raw_action": 29,
}


loco_arm_tracking_v19_fixed = ObservationConfig(
    obs_dict={"actor_obs": sorted(_V19_FIXED_TERMS)},
    obs_dims=_V19_FIXED_TERMS,
    obs_scales={**{k: 1.0 for k in _V19_FIXED_TERMS}, "base_ang_vel": 0.25, "dof_vel": 0.05, "ee_body_twist": 0.05},
    history_length_dict={"actor_obs": 1},
)

