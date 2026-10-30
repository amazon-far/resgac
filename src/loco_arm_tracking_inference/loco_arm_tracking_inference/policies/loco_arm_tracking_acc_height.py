"""ACC + Height Loco-Arm Tracking Policy (GAC).

Extends LocoArmTrackingACCPolicy with base height command observation.
The actor receives base_height_command (the target); base_height_error
is critic-only (privileged) during training.

Observation layout (alphabetical term order, matching training actor):
    arm_command(18) | base_ang_vel(3) | base_height_command(1) |
    command_ang_vel(1) | command_lin_vel(2) |
    controller_arm_joint_command(14) | cos_phase(2) |
    dof_pos_relative(29) | dof_vel(29) | ee_body_twist(12) |
    ee_error_pose(18) | ee_error_pose_tanh(6) |
    last_residual_policy_action(29) | prev_prev_action(29) |
    projected_gravity(3) | sin_phase(2)

Per-step dim: 18+3+1+1+2+14+2+29+29+12+18+6+29+29+3+2 = 198

Policy type: ``loco_arm_tracking_acc_height``
"""

import numpy as np

from holosoma_inference.config.config_types.inference import InferenceConfig

from .loco_arm_tracking_acc import LocoArmTrackingACCPolicy
from .mixins import HeightCommandMixin


class LocoArmTrackingACCHeightPolicy(HeightCommandMixin, LocoArmTrackingACCPolicy):
    """Loco-arm tracking GAC + ACC + height command.

    Adds base_height_command observation to the loco-arm ACC layout.
    Height command defaults to 0.73m and can be adjusted at runtime
    with z (up) / c (down) keys, bounded to [0.57, 0.78].
    """

    _policy_label = "ACC+Height loco arm tracking"

    def _pre_super_init(self, config: InferenceConfig):
        super()._pre_super_init(config)
        self._init_height_command_state()

    # ====================================================================
    # Observation (override to include height term)
    # ====================================================================

    def _build_observation(self, robot_state_data, base_arm_actions):
        """Build ACC+Height loco-arm-tracking observation vector.

        Same as loco-arm ACC but inserts base_height_command(1) after
        base_ang_vel, matching alphabetical concatenation order.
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
        arm_command = self._build_arm_command(ref_left, ref_right)
        common = self._build_common_obs_components(state)
        ee_error_pose = self._build_ee_error_pose(kin, ref_left, ref_right)
        ee_error_pose_tanh = self._build_ee_error_pose_tanh(
            kin, ref_left, ref_right
        )

        # Phase signals
        sin_phase = np.sin(self.phase[0, :])  # (2,)
        cos_phase = np.cos(self.phase[0, :])  # (2,)

        # Height tracking term
        base_height_command = np.array([self._target_base_height])

        # Concatenate in alphabetical order
        parts = [
            arm_command,                            # arm_command (18)
            common["base_ang_vel"],                 # base_ang_vel (3)
            base_height_command,                    # base_height_command (1)
            self.ang_vel_command.flatten(),          # command_ang_vel (1)
            self.lin_vel_command.flatten(),          # command_lin_vel (2)
            base_arm_actions,                       # controller_arm_joint_command (14)
            cos_phase,                              # cos_phase (2)
            common["dof_pos_relative"],             # dof_pos_relative (29)
            common["dof_vel_scaled"],               # dof_vel (29)
            self._compute_ee_body_twist(            # ee_body_twist (12)
                kin, state["dof_vel"], state
            ) * 0.05,
            ee_error_pose,                          # ee_error_pose (18)
            ee_error_pose_tanh,                     # ee_error_pose_tanh (6)
            self.last_residual_policy_action,       # last_residual_policy_action (29)
            self._prev_raw_action,                  # prev_prev_action (29)
            common["projected_gravity"],            # projected_gravity (3)
            sin_phase,                              # sin_phase (2)
        ]

        return np.concatenate(parts).reshape(1, -1)

    # Inference flows through the parent template; HeightCommandMixin's
    # _post_tick_hook prints the current height command each tick.
