"""Observation-shaping helpers for arm-tracking policies.

Split out of the original ``arm_tracking_base``. The mixin in this module
operates on these attributes provided by the host:
    self.pose_error, self.integral_error, self.ee_body_twist_state
    self.leaky_sigma, self.max_integral,
    self.integral_gate_width_pos, self.integral_gate_width_rot
    self.tml_default_pos_mujoco, self._sensor_noise_rng
    self.config, self.pinocchio_robot
    self._use_angular_base_jacobian
plus everything required by the FK / reference-frame helpers in
:mod:`.frames`.
"""

from __future__ import annotations

import numpy as np

from holosoma_inference.utils.math.quat import (
    matrix_from_quat,
    quat_rotate_inverse,
)

from .frames import hat_map, vee_map


class _ObsMixin:
    """Pose/twist/integral observation primitives shared by all arm-tracking variants."""

    # ------------------------------------------------------------------
    # Per-tick observation builders
    # ------------------------------------------------------------------

    def _build_arm_command(self, ref_left, ref_right):
        """Build arm_command (18,): pos(3) + rot6d(6) per arm."""
        return np.concatenate([
            ref_left[:3, 3],
            ref_left[:3, :2].T.flatten(),
            ref_right[:3, 3],
            ref_right[:3, :2].T.flatten(),
        ])

    def _build_ee_error_pose(self, kin, cmd_left, cmd_right):
        """Build ee_error_pose (18,): configuration error per arm."""
        R_WR, p_WR = self._compute_reference_frame_pose(kin)
        parts = []
        for side, cmd in [("left", cmd_left), ("right", cmd_right)]:
            p_WE = kin[side]["p"]
            R_WE = kin[side]["R"]
            p_RE = R_WR.T @ (p_WE - p_WR)
            R_RE = R_WR.T @ R_WE
            cmd_p = cmd[:3, 3]
            cmd_R = cmd[:3, :3]
            pos_err = cmd_R.T @ (p_RE - cmd_p)
            rot_err = cmd_R.T @ R_RE
            rot_err_6d = rot_err[:, :2].T.flatten()
            parts.extend([pos_err, rot_err_6d])
        return np.concatenate(parts)

    def _build_ee_error_pose_tanh(
        self, kin, cmd_left, cmd_right, temperature: float = 0.01
    ):
        """Build ee_error_pose_tanh (6,): tanh-saturated position error per arm.

        Applies ``tanh(pos_error / temperature)`` so that small errors produce
        O(1) signals while large errors are clamped. Default temperature of
        0.01 m gives a linear regime of roughly ±5 mm.
        """
        R_WR, p_WR = self._compute_reference_frame_pose(kin)
        parts = []
        for side, cmd in [("left", cmd_left), ("right", cmd_right)]:
            p_WE = kin[side]["p"]
            p_RE = R_WR.T @ (p_WE - p_WR)
            cmd_p = cmd[:3, 3]
            cmd_R = cmd[:3, :3]
            pos_err = cmd_R.T @ (p_RE - cmd_p)
            parts.append(np.tanh(pos_err / temperature))
        return np.concatenate(parts)

    # ------------------------------------------------------------------
    # Pose-error / integral state (matches training-side ArmControllerBase)
    # ------------------------------------------------------------------

    def _compute_body_frame_pose_error(self, kin, cmd_left, cmd_right):
        """Compute body-frame pose error [e_p(3), e_R(3)] per arm.

        Updates ``self.pose_error`` in-place and returns (12,).
        """
        R_WR, p_WR = self._compute_reference_frame_pose(kin)
        for side, cmd in [("left", cmd_left), ("right", cmd_right)]:
            p_WE = kin[side]["p"]
            R_WE = kin[side]["R"]
            p_RE = R_WR.T @ (p_WE - p_WR)
            R_RE = R_WR.T @ R_WE
            cmd_p = cmd[:3, 3]
            cmd_R = cmd[:3, :3]
            pos_error = p_RE - cmd_p
            e_p = R_RE.T @ pos_error
            e_R = vee_map(cmd_R.T @ R_RE - R_RE.T @ cmd_R)
            self.pose_error[side][:] = np.concatenate([e_p, e_R])
        return np.concatenate([self.pose_error["left"], self.pose_error["right"]])

    def _update_integral_error(self, dt: float):
        """Leaky-integral update with Gaussian gating per arm.

        Matches training-side ``ArmControllerBase._update_integral``:
            gate_pos = exp(-(||e_p|| / gate_width_pos)^2)
            gate_rot = exp(-(||e_R|| / gate_width_rot)^2)
            I_new = I_old * (1 - sigma * dt) + e * dt * gate
        Then clamps to [-max_integral, max_integral].
        """
        for side in ("left", "right"):
            err = self.pose_error[side]
            prev = self.integral_error[side]

            pos_norm = np.linalg.norm(err[:3])
            rot_norm = np.linalg.norm(err[3:])

            gate_pos = np.exp(-(pos_norm / self.integral_gate_width_pos) ** 2)
            gate_rot = np.exp(-(rot_norm / self.integral_gate_width_rot) ** 2)
            gate = np.concatenate([
                np.full(3, gate_pos),
                np.full(3, gate_rot),
            ])

            updated = prev * (1.0 - self.leaky_sigma * dt) + err * dt * gate
            self.integral_error[side][:] = np.clip(
                updated, -self.max_integral, self.max_integral
            )

    def _build_integral_error_obs(self):
        """Return integral error observation (12,): left(6) + right(6).

        Scaled by 100.0 to match training-side ``controller_integral_error``
        ObsTermCfg (scale=100.0).
        """
        return np.concatenate([
            self.integral_error["left"],
            self.integral_error["right"],
        ]) * 100.0

    def _reset_shared_obs_state(self):
        """Reset all shared observation state (pose error, integral, twist)."""
        for side in ("left", "right"):
            self.pose_error[side][:] = 0.0
            self.integral_error[side][:] = 0.0
            self.ee_body_twist_state[side][:] = 0.0

    # ------------------------------------------------------------------
    # Common (rotation, gravity, ang vel, dof) features
    # ------------------------------------------------------------------

    def _build_common_obs_components(self, state):
        """Build the observation components shared by all arm-tracking variants.

        Returns a dict with: base_rot6d(6), projected_gravity(3),
        base_ang_vel(3), dof_pos_relative(29), dof_vel_scaled(29).

        When ``config.task.sensor_noise`` is True, Gaussian noise is injected
        on raw signals *before* scaling (matching training observation order).
        """
        bq = state["base_quat_wxyz"]
        R_base = matrix_from_quat(bq.reshape(1, 4))[0]
        base_rot6d = R_base[:, :2].T.flatten()

        gravity_world = np.array([[0, 0, -1]])
        projected_gravity = quat_rotate_inverse(
            bq.reshape(1, 4), gravity_world
        ).flatten()

        ang_vel_raw = state["ang_vel"]
        dof_pos_raw = state["dof_pos"] - self.tml_default_pos_mujoco
        dof_vel_raw = state["dof_vel"]

        # Inject sensor noise before scaling (matching training order)
        if getattr(self.config.task, "sensor_noise", False):
            rng = self._sensor_noise_rng
            task = self.config.task
            ang_vel_raw = ang_vel_raw + rng.normal(0, task.sensor_noise_ang_vel, ang_vel_raw.shape)
            dof_pos_raw = dof_pos_raw + rng.normal(0, task.sensor_noise_dof_pos, dof_pos_raw.shape)
            dof_vel_raw = dof_vel_raw + rng.normal(0, task.sensor_noise_dof_vel, dof_vel_raw.shape)
            projected_gravity = projected_gravity + rng.normal(0, task.sensor_noise_gravity, projected_gravity.shape)

        # Apply EMA low-pass filter to dof_vel before scaling
        if getattr(self, "_use_dof_vel_lpf", False):
            dof_vel_raw = (
                self._dof_vel_lpf_alpha * dof_vel_raw
                + (1.0 - self._dof_vel_lpf_alpha) * self._dof_vel_lpf_prev
            )
            self._dof_vel_lpf_prev[:] = dof_vel_raw

        return dict(
            base_rot6d=base_rot6d,
            projected_gravity=projected_gravity,
            base_ang_vel=ang_vel_raw * 0.25,
            dof_pos_relative=dof_pos_raw,
            dof_vel_scaled=dof_vel_raw * 0.05,
        )

    # ------------------------------------------------------------------
    # End-effector body twist (enriched obs)
    # ------------------------------------------------------------------

    def _compute_ee_body_twist(self, kin, dof_vel, state=None):
        """Compute body-frame EE twist relative to reference frame (12,).

        Order: [left_lin(3), left_ang(3), right_lin(3), right_ang(3)]

        Args:
            kin: FK result dict from _run_fk.
            dof_vel: joint velocities in simulator order.
            state: robot state dict (needed when use_angular_base_jacobian=True
                   for ω_body → ω_world conversion).
        """
        if self._use_angular_base_jacobian and state is not None:
            qdot = self._build_qdot_full(state, dof_vel)
        else:
            qdot = dof_vel[self.pinocchio_robot.real2pinocchio_index]

        # Raw pelvis frame, not the possibly-retargeted pose frame: p_WR here
        # sets the adjoint origin and must match the frame J_WR_Cr is built from.
        _, p_WR = self._compute_raw_reference_frame_pose(kin)
        J_WR_Cr = self._compute_reference_frame_jacobian(kin)

        parts = []
        for side in ("left", "right"):
            if self._use_angular_base_jacobian:
                J_WE_Ce = kin[side]["J_full"]
            else:
                J_WE_Ce = kin[side]["J"]
            p_WE = kin[side]["p"]
            R_WE = kin[side]["R"]

            # Adjoint Ad_{Ce,Cr}: shift from EE Cartesian to reference frame Cartesian
            p_CeCr = -p_WE + p_WR
            Ad = np.eye(6)
            Ad[:3, 3:] = hat_map(p_CeCr)

            # Relative Jacobian in world frame
            J_RE_Ce = J_WE_Ce - Ad @ J_WR_Cr

            # Transform to EE body frame
            R_EW = R_WE.T
            Ad_CeE = np.zeros((6, 6))
            Ad_CeE[:3, :3] = R_EW
            Ad_CeE[3:, 3:] = R_EW
            J_RE_E = Ad_CeE @ J_RE_Ce

            twist = J_RE_E @ qdot
            parts.append(twist)

        return np.concatenate(parts)  # (12,)
