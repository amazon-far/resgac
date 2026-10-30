"""GAC Arm Tracking Policy (RL + Geometric Admittance Controller).

Combines the RL policy with a Jacobian-based Geometric Admittance
Controller (GAC) for end-effector tracking.
The RL policy provides residual corrections on top of the controller
baseline for the arm joints, while directly controlling the leg joints.

Key features:
- GAC controller and RL policy run every tick
- Observation includes controller_arm_joint_command (14) and
  last_residual_policy_action (29)
- Arm actions = controller baseline + clipped & scaled RL residuals

Observation layout (alphabetical term order, matching training):
    arm_command(18) | base_ang_vel(3) | controller_arm_joint_command(14) |
    controller_integral_error(12, integral only) |
    dof_pos_relative(29) | dof_vel(29) | ee_body_twist(12, enriched only) |
    ee_error_pose(18) | ee_error_pose_tanh(6) |
    last_residual_policy_action(29) | projected_gravity(3)

Per-term dims add up as follows:
    Base (plain GAC):
        18 + 3 + 14 + 29 + 29 + 18 + 6 + 29 + 3 = 149
    Enriched (+ ee_body_twist):
        149 + 12 = 161
    Integral (+ controller_integral_error):
        149 + 12 = 161
    Enriched + integral:
        149 + 12 + 12 = 173
"""

import numpy as np
import pinocchio as pin

from holosoma_inference.config.config_types.inference import InferenceConfig
from scipy.linalg import block_diag

from .arm_tracking_base import (
    BaseArmTrackingPolicy,
    MUJOCO_ARM_INDICES,
    MUJOCO_LEFT_ARM,
    MUJOCO_RIGHT_ARM,
    vee_map,
)


class GACArmTrackingPolicy(BaseArmTrackingPolicy):
    """Whole-body tracking policy using GAC + RL residuals.

    Extends BaseArmTrackingPolicy with:
    - Geometric Admittance Controller for arm joint targets
    - GAC-specific observation terms (controller_arm_joint_command,
      last_residual_policy_action)
    """

    _policy_label = "GAC arm tracking"

    def _pre_super_init(self, config: InferenceConfig):
        # GAC observation state
        self.last_controller_arm_cmd = np.zeros(14)
        self.last_residual_policy_action = np.zeros(29)

        # GAC controller parameters (matching holosoma's envs/arm_tracking/gac_controller.py)
        self.nullspace_damping = 0.0025
        self.use_nullspace_rest_posture = True
        self.k_null = 50.0
        self.gac_damping_ratio = float(config.task.gac_damping_ratio)
        if self.gac_damping_ratio <= 0.0:
            raise ValueError(
                "task.gac_damping_ratio must be greater than zero, got "
                f"{self.gac_damping_ratio}"
            )

        # Arm residual scaling — overridden in _setup_policy_extra based on
        # enable_arm_action_scale_override (set by the base class after this).
        self.arm_residual_scale = 3.0
        self.alpha_policy = 1.0  # 0 = controller-only, 1 = full residual RL

        # Enriched observation flag
        policy_type = getattr(config.task, "policy_type", "")
        self.enriched_obs = "enriched" in policy_type
        # Integral error observation flag
        self.use_integral_obs = "integral" in policy_type

    def _setup_policy_extra(self, meta: dict):
        if self.enable_arm_action_scale_override:
            self.arm_residual_scale = 0.75

        # Optional execution-time LPF (applies to any GAC variant)
        self._use_action_lpf = getattr(self.config.task, "action_lpf", False)
        if self._use_action_lpf:
            from .lpf_mixin import LPFMixin
            # Use LPF cutoff freqs from config
            torso_only = getattr(self.config.task, "action_lpf_torso_only", False)
            if torso_only:
                # Only filter torso; arms and legs pass through (alpha=1.0 via high cutoff)
                self._LPF_CUTOFF_FREQS = {
                    "arms": 1e6,
                    "torso": self.config.task.action_lpf_cutoff_torso,
                    "legs": 1e6,
                }
            else:
                self._LPF_CUTOFF_FREQS = {
                    "arms": self.config.task.action_lpf_cutoff_arms,
                    "torso": self.config.task.action_lpf_cutoff_torso,
                    "legs": self.config.task.action_lpf_cutoff_legs,
                }
            # Bind LPF methods from mixin
            for method_name in ("_lpf_init", "_lpf_filter", "_lpf_reset", "_lpf_get_group_indices"):
                setattr(self, method_name, getattr(LPFMixin, method_name).__get__(self))
            self._lpf_init()

    # ====================================================================
    # Inference
    # ====================================================================

    def rl_inference(self, robot_state_data):
        """Template: ticker reset → control → obs → ONNX → merge → record.

        Subclasses customise behaviour by overriding the small hooks
        ``_run_onnx``, ``_post_inference_hook``, and ``_post_tick_hook``.
        """
        self._reset_motion_ticker_if_idle()

        # Controller runs every tick with fresh sensor data
        base_arm_actions = self.calculate_control(robot_state_data)

        obs = self._build_observation(robot_state_data, base_arm_actions)
        action_mujoco_raw = self._run_onnx(obs)

        self._post_inference_hook(action_mujoco_raw)

        raw_action = self._build_raw_action(action_mujoco_raw)
        if self._use_action_lpf:
            raw_action = self._lpf_filter(raw_action)

        self._compute_q_target(raw_action, base_arm_actions)
        self._update_action_state(action_mujoco_raw, base_arm_actions)

        if self.motion_clip_progressing:
            self._record_eef_extras(self._last_ref_left, self._last_ref_right)
            self._set_motion_timestep()
            self.tml_motion_ticker = self.curr_motion_timestep

        self._post_tick_hook()

        return self.scaled_policy_action

    # ====================================================================
    # Inference template helpers
    # ====================================================================

    def _reset_motion_ticker_if_idle(self):
        """Hold the ticker at the configured start while motion isn't running."""
        if not self.motion_clip_progressing:
            self.timestep_util.reset(
                start_timestep=self.config.task.motion_start_timestep
            )
            self.curr_motion_timestep = self.timestep_util.timestep
            self.tml_motion_ticker = self.curr_motion_timestep

    def _run_onnx(self, obs):
        """Run the ONNX session and return the raw action vector.

        Subclasses with extra outputs override.
        """
        input_name = self.onnx_input_names[0]
        ort_inputs = {input_name: obs.astype(np.float32)}
        ort_outs = self.onnx_policy_session.run(None, ort_inputs)
        return ort_outs[0].flatten()

    def _build_raw_action(self, action_mujoco_raw):
        """Pre-merge action vector: legs + torso direct, arm residuals clipped/scaled."""
        raw_action = np.zeros(self.num_dofs, dtype=np.float32)
        raw_action[:12] = action_mujoco_raw[:12]      # legs
        raw_action[12:15] = action_mujoco_raw[12:15]  # torso
        raw_action[MUJOCO_ARM_INDICES] = (
            np.clip(action_mujoco_raw[MUJOCO_ARM_INDICES], -1.0, 1.0)
            * self.arm_residual_scale
        )
        return raw_action

    def _compute_q_target(self, raw_action, base_arm_actions):
        """Merge legs/torso and (controller + arm residuals) into q_target."""
        combined = raw_action.copy()
        combined[MUJOCO_ARM_INDICES] = base_arm_actions + raw_action[MUJOCO_ARM_INDICES]

        q_target = (
            combined * self.tml_action_scale_mujoco
            + self.tml_default_pos_mujoco
        )
        self.scaled_policy_action = (
            q_target - self.default_dof_angles
        ).reshape(1, -1)

    def _update_action_state(self, action_mujoco_raw, base_arm_actions):
        """Stash this tick's actions for next tick's observation builders."""
        self.tml_last_action = action_mujoco_raw.copy()
        residual = action_mujoco_raw.copy()
        residual[MUJOCO_ARM_INDICES] = (
            np.clip(residual[MUJOCO_ARM_INDICES], -1.0, 1.0)
            * self.arm_residual_scale
            * self.alpha_policy
        )
        self.last_residual_policy_action = residual
        self.last_controller_arm_cmd = base_arm_actions

    # ====================================================================
    # Observation
    # ====================================================================

    def _build_observation(self, robot_state_data, base_arm_actions):
        """Build the GAC arm-tracking observation vector.

        Reuses ``self._cached_state`` and ``self._cached_kin`` computed by
        ``calculate_control`` on the same tick to avoid redundant FK.
        """
        state = self._cached_state
        kin = self._cached_kin
        self._ensure_heading_initialized(state["base_quat_wxyz"])

        mid = min(self.tml_motion_ticker, self.motion_length - 1)
        self.ref_joint_pos = self.ref_q_pos[mid]
        self.ref_joint_vel = self.ref_q_vel[mid]

        cmd_left, cmd_right = self._get_current_reference_eef_poses(mid)
        cmd_left, cmd_right = self._commands_to_reference_frame(
            cmd_left, cmd_right, kin
        )

        arm_command = self._build_arm_command(cmd_left, cmd_right)
        ee_error_pose = self._build_ee_error_pose(kin, cmd_left, cmd_right)
        ee_error_pose_tanh = self._build_ee_error_pose_tanh(kin, cmd_left, cmd_right)
        common = self._build_common_obs_components(state)

        parts = [
            arm_command,                            # (18)
            common["base_ang_vel"],                 # (3)
        ]
        parts.append(base_arm_actions)              # (14) controller_arm_joint_command
        if self.use_integral_obs:
            parts.append(self._build_integral_error_obs())  # (12) controller_integral_error
        parts.extend([
            common["dof_pos_relative"],             # (29)
            common["dof_vel_scaled"],               # (29)
        ])
        if self.enriched_obs:
            parts.append(
                self._compute_ee_body_twist(kin, state["dof_vel"], state) * 0.05
            )                                       # (12)
        parts.extend([
            ee_error_pose,                          # (18)
            ee_error_pose_tanh,                     # (6)
            self.last_residual_policy_action,       # (29) last_action
            common["projected_gravity"],            # (3)
        ])

        return np.concatenate(parts).reshape(1, -1)

    # ====================================================================
    # Obs buffer override (GAC-specific terms)
    # ====================================================================

    def get_current_obs_buffer_dict(self, robot_state_data):
        d = super().get_current_obs_buffer_dict(robot_state_data)
        d["last_residual_policy_action"] = (
            self.last_residual_policy_action.reshape(1, -1)
        )
        d["controller_arm_joint_command"] = (
            self.last_controller_arm_cmd.reshape(1, -1)
        )
        return d


    # ====================================================================
    # GAC Controller
    # ====================================================================

    def calculate_control(self, robot_state_data):
        """Geometric Admittance Control matching the training gac_controller.

        Computes arm joint position targets via task-space impedance control
        with damped least-squares IK on the arm-only Jacobian slice.

        Returns NORMALIZED arm actions (14,) in Mujoco arm order:
            action = (q_cmd - default_dof_pos) / action_scale

        Side-effects: caches ``self._cached_state`` and ``self._cached_kin``
        so that ``_build_observation`` can reuse them on the same tick.
        """
        mid = min(self.tml_motion_ticker, self.motion_length - 1)
        cmd_left, cmd_right = self._get_current_reference_eef_poses(mid)

        # Stash for eval logging
        self._last_ref_left = cmd_left
        self._last_ref_right = cmd_right

        state = self._extract_robot_state(robot_state_data)
        joint_pos = state["dof_pos"]
        joint_vel = robot_state_data[
            0,
            7 + self.num_dofs + 6: 7 + self.num_dofs + 6 + self.num_dofs,
        ]

        kin, _ = self._run_fk(
            state["base_pos"], state["base_quat_wxyz"], joint_pos
        )

        # Cache for _build_observation to avoid redundant computation
        self._cached_state = state
        self._cached_kin = kin

        # Reference frame pose (may be retargeted by a subclass) for the
        # pose-error/wrench terms, and the raw pelvis origin for the velocity
        # terms. Keeping them separate ensures the adjoint origin always
        # matches the frame J_WR_Cr was built from.
        R_WR, p_WR = self._compute_reference_frame_pose(kin)
        _, p_WR_raw = self._compute_raw_reference_frame_pose(kin)
        J_WR_Cr = self._compute_reference_frame_jacobian(kin)

        # Convert commands to reference frame
        cmd_left, cmd_right = self._commands_to_reference_frame(
            cmd_left, cmd_right, kin
        )
        self._last_ref_left = cmd_left
        self._last_ref_right = cmd_right

        # Pinocchio-ordered joint velocity
        dof_pos_pin = joint_pos[self.pinocchio_robot.real2pinocchio_index]
        qdot_j = joint_vel[self.pinocchio_robot.real2pinocchio_index]

        # print("gac damping ratio:", self.gac_damping_ratio)

        # --- GIC gains (matching the training gac_controller.py) ---
        K_p = np.eye(3) * 5000
        K_R = np.eye(3) * 5000
        K_d = (
            np.sqrt(block_diag(K_p, K_R))
            * 2
            * self.gac_damping_ratio
        )
        M = np.diag([1.0, 1.0, 1.0, 1.5, 1.5, 1.5]) * 1.5
        M_inv = np.linalg.inv(M)

        arms = {
            "left": dict(
                ee=kin["left"], cmd=cmd_left,
                mask_idx=MUJOCO_LEFT_ARM, pin_idx=self.pinocchio_left_arm,
            ),
            "right": dict(
                ee=kin["right"], cmd=cmd_right,
                mask_idx=MUJOCO_RIGHT_ARM, pin_idx=self.pinocchio_right_arm,
            ),
        }

        qdot_cmd = np.zeros_like(qdot_j)

        # Build full qdot with angular base velocity for angj mode
        if self._use_angular_base_jacobian:
            self._qdot_full = self._build_qdot_full(state, joint_vel)

        for _side, info in arms.items():
            ee = info["ee"]
            cmd = info["cmd"]

            if self._use_angular_base_jacobian:
                J_WE_Ce = ee["J_full"]
            else:
                J_WE_Ce = ee["J"]
            p_WE = ee["p"]
            R_WE = ee["R"]

            # Relative Jacobian at EE origin, world-aligned axes
            # J_RE_Ce = J_WE_Ce - Ad_{Ce,Cr} @ J_WR_Cr
            # Uses the raw pelvis origin so the adjoint matches J_WR_Cr.
            p_CeCr = -p_WE + p_WR_raw
            Ad_CeCr = np.eye(6)
            Ad_CeCr[:3, 3:] = pin.skew(p_CeCr)
            J_RE_Ce = J_WE_Ce - Ad_CeCr @ J_WR_Cr

            # Transform to EE body frame
            Ad_CeE = np.eye(6)
            Ad_CeE[:3, :3] = R_WE.T
            Ad_CeE[3:, 3:] = R_WE.T
            J_RE_E = Ad_CeE @ J_RE_Ce

            # Pose of EE in reference frame
            p_RE = R_WR.T @ (p_WE - p_WR)
            R_RE = R_WR.T @ R_WE

            # Command target assumed to be defined in the reference frame
            cmd_p = cmd[:3, 3]
            cmd_R = cmd[:3, :3]

            # GIC wrench
            f_p = R_RE.T @ cmd_R @ K_p @ cmd_R.T @ (p_RE - cmd_p)
            f_R = vee_map(K_R @ cmd_R.T @ R_RE - R_RE.T @ cmd_R @ K_R)
            f_g = np.concatenate([f_p, f_R])

            # Body twist: use full qdot (with angular base vel) when flag is on
            if self._use_angular_base_jacobian:
                V_RE_E = J_RE_E @ self._qdot_full
            else:
                V_RE_E = J_RE_E @ qdot_j
            V_next = V_RE_E + self.dt * M_inv @ (-f_g - K_d @ V_RE_E)

            # Arm-only Jacobian slice + damped least-squares
            # When using full Jacobian, arm columns are offset by 6
            if self._use_angular_base_jacobian:
                J_arm = J_RE_E[:, 6 + np.array(info["pin_idx"])]
            else:
                J_arm = J_RE_E[:, info["pin_idx"]]
            A = J_arm @ J_arm.T + self.nullspace_damping * np.eye(6)

            x_task = np.linalg.solve(A, V_next)
            qdot_task = J_arm.T @ x_task

            if self.use_nullspace_rest_posture:
                q_arm = dof_pos_pin[info["pin_idx"]]
                q_rest_mujoco = self.tml_default_pos_mujoco[info["mask_idx"]]
                local_order = np.argsort(info["pin_idx"])
                q_rest_pin = q_rest_mujoco[local_order]
                qdot_rest = -self.k_null * (q_arm - q_rest_pin)
                J_qdot_rest = J_arm @ qdot_rest
                x_null = np.linalg.solve(A, J_qdot_rest)
                qdot_null = qdot_rest - J_arm.T @ x_null
                qdot_task = qdot_task + qdot_null

            qdot_cmd[info["pin_idx"]] = qdot_task

        # Integrate arm joints and convert back to Mujoco ordering
        q_full = joint_pos + self.dt * qdot_cmd[self.pinocchio2real_index]
        q_arm_cmd = q_full[MUJOCO_ARM_INDICES]

        # Update shared observation state (pose error + integral)
        self._compute_body_frame_pose_error(kin, cmd_left, cmd_right)
        if self.use_integral_obs:
            self._update_integral_error(self.dt)

        # Normalize: action = (q_cmd - default_dof_pos) / action_scale
        arm_default = self.tml_default_pos_mujoco[MUJOCO_ARM_INDICES]
        arm_scale = np.maximum(
            self.tml_action_scale_mujoco[MUJOCO_ARM_INDICES], 1e-8
        )

        return (q_arm_cmd - arm_default) / arm_scale
