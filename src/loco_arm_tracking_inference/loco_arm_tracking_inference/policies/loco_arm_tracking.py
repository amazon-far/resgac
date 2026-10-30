"""Loco-Arm Tracking Policy: locomotion + arm EEF tracking with GAC.

Combines locomotion velocity commands (keyboard W/A/S/D/Q/E/Z, joystick
sticks) with arm end-effector tracking from a precomputed reference motion
.npz file, using a Geometric Admittance Controller (GAC) for the arm joints.

The RL policy provides residual corrections on top of the GAC controller
baseline for the arm joints, while directly controlling the leg joints.
Matches the training-side loco_arm_tracking GAC observation space.

Observation layout (alphabetical term order, matching training GAC variant):
    arm_command(18) | base_ang_vel(3) | command_ang_vel(1) |
    command_lin_vel(2) | controller_arm_joint_command(14) |
    cos_phase(2) | dof_pos_relative(29) | dof_vel(29) |
    ee_body_twist(12) | ee_error_pose(18) | ee_error_pose_tanh(6) |
    last_residual_policy_action(29) | projected_gravity(3) | sin_phase(2)
Total: 168
"""

import numpy as np

from holosoma_inference.config.config_types.inference import InferenceConfig

from .arm_tracking_gac import GACArmTrackingPolicy
from .mixins import LocomotionMixin


class LocoArmTrackingPolicy(LocomotionMixin, GACArmTrackingPolicy):
    """Combined locomotion + arm EEF tracking inference policy with GAC.

    Inherits the GAC controller infrastructure from
    GACArmTrackingPolicy and adds:
    - Locomotion velocity command handling (keyboard + joystick)
    - Phase-based gait clock (sin/cos phase signals)
    - Extended observation vector with velocity commands and phase
    """

    _policy_label = "loco arm tracking"

    def _pre_super_init(self, config: InferenceConfig):
        super()._pre_super_init(config)
        self._init_locomotion_state()

    # ====================================================================
    # Observation construction (overrides GAC parent)
    # ====================================================================

    def _build_observation(self, robot_state_data, base_arm_actions):
        """Build observation vector with GAC terms + locomotion commands + phase.

        Extends the GAC observation with command_lin_vel, command_ang_vel,
        sin_phase, and cos_phase. Uses cached state/kin from calculate_control.
        """
        state = self._cached_state
        kin = self._cached_kin
        self._ensure_heading_initialized(state["base_quat_wxyz"])

        mid = min(self.tml_motion_ticker, self.motion_length - 1)
        self.ref_joint_pos = self.ref_q_pos[mid]
        self.ref_joint_vel = self.ref_q_vel[mid]

        ref_left, ref_right = self._get_current_reference_eef_poses(mid)

        R_WP = kin["pelvis"]["R"]
        p_WP = kin["pelvis"]["p"]

        ref_left, ref_right = self._commands_to_reference_frame(ref_left, ref_right, kin)

        # Build observation terms (alphabetical order)
        arm_command = self._build_arm_command(ref_left, ref_right)       # (18,)
        common = self._build_common_obs_components(state)
        ee_error_pose = self._build_ee_error_pose(kin, ref_left, ref_right)  # (18,)
        ee_error_pose_tanh = self._build_ee_error_pose_tanh(kin, ref_left, ref_right)  # (6,)

        # Phase signals
        sin_phase = np.sin(self.phase[0, :])  # (2,)
        cos_phase = np.cos(self.phase[0, :])  # (2,)

        # Concatenate in alphabetical order
        parts = [
            arm_command,                            # arm_command (18)
            common["base_ang_vel"],                 # base_ang_vel (3)
            self.ang_vel_command.flatten(),          # command_ang_vel (1)
            self.lin_vel_command.flatten(),          # command_lin_vel (2)
            base_arm_actions,                       # controller_arm_joint_command (14)
            cos_phase,                              # cos_phase (2)
            common["dof_pos_relative"],             # dof_pos_relative (29)
            common["dof_vel_scaled"],               # dof_vel (29)
            self._compute_ee_body_twist(kin, state["dof_vel"], state) * 0.05,  # ee_body_twist (12)
            ee_error_pose,                          # ee_error_pose (18)
            ee_error_pose_tanh,                     # ee_error_pose_tanh (6)
            self.last_residual_policy_action,       # last_residual_policy_action (29)
            common["projected_gravity"],            # projected_gravity (3)
            sin_phase,                              # sin_phase (2)
        ]

        return np.concatenate(parts).reshape(1, -1)

    # Inference flows through the parent template; LocomotionMixin's
    # _post_tick_hook advances the gait phase clock and logs velocities.
