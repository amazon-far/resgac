"""ACC Loco-Arm Tracking Policy (Action Chunking with Correction + GAC).

Extends the loco-arm tracking GAC policy with action history: the
observation includes the last TWO steps of the residual policy action
(as separate terms, matching training alphabetical concatenation order).

Key difference from loco-arm GAC:
- Adds prev_prev_action(29) as a separate observation term after
  last_residual_policy_action(29), matching the training-side alphabetical
  concatenation order.

Observation layout (alphabetical term order, matching training):
    arm_command(18) | base_ang_vel(3) | command_ang_vel(1) |
    command_lin_vel(2) | controller_arm_joint_command(14) |
    cos_phase(2) | dof_pos_relative(29) | dof_vel(29) |
    ee_body_twist(12) | ee_error_pose(18) | ee_error_pose_tanh(6) |
    last_residual_policy_action(29) | prev_prev_action(29) |
    projected_gravity(3) | sin_phase(2)

Per-term dims:
    18 + 3 + 1 + 2 + 14 + 2 + 29 + 29 + 12 + 18 + 6 + 29 + 29 + 3 + 2 = 197

Policy type: ``loco_arm_tracking_acc``
"""

import numpy as np

from holosoma_inference.config.config_types.inference import InferenceConfig

from .loco_arm_tracking import LocoArmTrackingPolicy
from .mixins import ActionHistoryMixin


class LocoArmTrackingACCPolicy(ActionHistoryMixin, LocoArmTrackingPolicy):
    """Loco-arm tracking GAC + RL with 2-step action history (ACC).

    Inherits all loco-arm GAC + locomotion logic. Overrides observation
    building to include prev_prev_action(29).
    """

    _policy_label = "ACC loco arm tracking"

    def _pre_super_init(self, config: InferenceConfig):
        super()._pre_super_init(config)
        self._init_action_history()

    # ====================================================================
    # Observation (override to include 2-step action history)
    # ====================================================================

    def _build_observation(self, robot_state_data, base_arm_actions):
        """Build the ACC loco-arm-tracking observation vector.

        Same as loco-arm GAC but adds prev_prev_action(29) after
        last_residual_policy_action, matching training alphabetical order.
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
        ee_error_pose = self._build_ee_error_pose(kin, ref_left, ref_right)
        ee_error_pose_tanh = self._build_ee_error_pose_tanh(kin, ref_left, ref_right)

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
            self._prev_raw_action,                  # prev_prev_action (29)
            common["projected_gravity"],            # projected_gravity (3)
            sin_phase,                              # sin_phase (2)
        ]

        return np.concatenate(parts).reshape(1, -1)

    # Inference flows through the parent template; ActionHistoryMixin's
    # _post_inference_hook advances prev_prev_action and LocomotionMixin's
    # _post_tick_hook updates the phase clock + logs velocity commands.
