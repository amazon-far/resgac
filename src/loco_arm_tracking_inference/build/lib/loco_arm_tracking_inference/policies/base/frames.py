"""Joint-ordering constants, FK + reference-frame helpers for arm tracking.

Split out of the original ``arm_tracking_base`` so policy lifecycle code,
observation shaping, and frame math each live in their own file.

The mixin in this module operates on these attributes provided by the host:
    self.pinocchio_robot, self.pelvis_frame_id,
    self.left_ee_frame_id, self.right_ee_frame_id,
    self._left_foot_frame_id, self._right_foot_frame_id,
    self._foot_sole_offset, self._nominal_height,
    self._height_command, self._height_estimation_mode,
    self.reference_frame, self._use_angular_base_jacobian,
    self._use_world_frame, self.motion_clip_progressing,
    self.ref_left_eef_pose, self.ref_right_eef_pose.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from holosoma_inference.config.config_values.robot import g1_29dof
from holosoma_inference.utils.math.quat import wxyz_to_xyzw


# ---------------------------------------------------------------------------
# Joint-ordering constants (G1 29-DOF)
# ---------------------------------------------------------------------------
# MuJoCo and the Unitree SDK list joints by body part (left leg, right leg,
# waist, left arm, right arm). Isaac lists them breadth-first through the
# kinematic tree, so joints at the same depth sit together. The ONNX metadata
# (default_joint_pos, action_scale) is in Isaac order.
_MUJOCO_JOINTS = tuple(g1_29dof.dof_names)
_ISAAC_JOINTS = tuple(
    f"{name}_joint"
    for depth in (
        ("left_hip_pitch", "right_hip_pitch", "waist_yaw"),
        ("left_hip_roll", "right_hip_roll", "waist_roll"),
        ("left_hip_yaw", "right_hip_yaw", "waist_pitch"),
        ("left_knee", "right_knee", "left_shoulder_pitch", "right_shoulder_pitch"),
        ("left_ankle_pitch", "right_ankle_pitch", "left_shoulder_roll", "right_shoulder_roll"),
        ("left_ankle_roll", "right_ankle_roll", "left_shoulder_yaw", "right_shoulder_yaw"),
        ("left_elbow", "right_elbow"),
        ("left_wrist_roll", "right_wrist_roll"),
        ("left_wrist_pitch", "right_wrist_pitch"),
        ("left_wrist_yaw", "right_wrist_yaw"),
    )
    for name in depth
)
# isaac_vector[ISAAC_TO_MUJOCO] is in MuJoCo order; mujoco_vector[MUJOCO_TO_ISAAC] in Isaac order.
ISAAC_TO_MUJOCO = np.array([_ISAAC_JOINTS.index(j) for j in _MUJOCO_JOINTS])
MUJOCO_TO_ISAAC = np.array([_MUJOCO_JOINTS.index(j) for j in _ISAAC_JOINTS])
MUJOCO_LEFT_ARM = np.array([15, 16, 17, 18, 19, 20, 21])
MUJOCO_RIGHT_ARM = np.array([22, 23, 24, 25, 26, 27, 28])
MUJOCO_ARM_INDICES = np.concatenate([MUJOCO_LEFT_ARM, MUJOCO_RIGHT_ARM])

# Default EEF hold poses (pelvis frame), used before motion starts.
DEFAULT_LEFT_EEF = np.eye(4)
DEFAULT_LEFT_EEF[:3, 3] = np.array([0.15, 0.20, 0.05])
DEFAULT_RIGHT_EEF = np.eye(4)
DEFAULT_RIGHT_EEF[:3, 3] = np.array([0.15, -0.20, 0.05])


def vee_map(m: np.ndarray) -> np.ndarray:
    """Extract 3-vector from a 3x3 skew-symmetric matrix (inverse of hat/skew)."""
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


def hat_map(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric (hat) matrix from a 3-vector."""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ])


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to wxyz quaternion via Pinocchio."""
    quat_xyzw = pin.Quaternion(R).coeffs()  # [x, y, z, w]
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])


class _FramesMixin:
    """Forward-kinematics, reference-frame, and height-estimation helpers."""

    # ------------------------------------------------------------------
    # FK
    # ------------------------------------------------------------------

    def _run_fk(self, base_pos, base_quat_wxyz, dof_pos):
        """Run Pinocchio FK + Jacobians and return pelvis/left/right frame data.

        Returns (kin, q) where kin[frame] has keys: J, p, R.
        When use_angular_base_jacobian is True, also includes J_full
        (with free-flyer columns 0:6).
        """
        root_ori_xyzw = wxyz_to_xyzw(base_quat_wxyz.reshape(1, 4))[0]
        dof_pos_pin = dof_pos[self.pinocchio_robot.real2pinocchio_index]
        q = np.concatenate([base_pos, root_ori_xyzw, dof_pos_pin])

        model = self.pinocchio_robot.robot_model
        data = self.pinocchio_robot.robot_data
        pin.computeJointJacobians(model, data, q)
        pin.framesForwardKinematics(model, data, q)

        use_full = self._use_angular_base_jacobian

        def pack_frame(frame_id):
            J_full = pin.getFrameJacobian(
                model, data, frame_id, pin.LOCAL_WORLD_ALIGNED
            )
            J = J_full[:, 6:]  # joints-only (skip free-flyer columns)
            oMf = data.oMf[frame_id]
            result = dict(J=J, p=oMf.translation.copy(), R=oMf.rotation.copy())
            if use_full:
                result["J_full"] = J_full.copy()
            return result

        kin = dict(
            pelvis=pack_frame(self.pelvis_frame_id),
            left=pack_frame(self.left_ee_frame_id),
            right=pack_frame(self.right_ee_frame_id),
        )
        return kin, q

    # ------------------------------------------------------------------
    # Reference frame
    # ------------------------------------------------------------------

    def _compute_reference_frame_pose(self, kin):
        """Compute the reference frame pose (R_WR, p_WR) in world coordinates.

        Subclasses may override this to retarget the frame used for *pose*
        quantities (see ``H0cFrameMixin``). Velocity/Jacobian terms must call
        :meth:`_compute_raw_reference_frame_pose` instead, which is never
        overridden — see the note there.
        """
        return self._compute_raw_reference_frame_pose(kin)

    def _compute_raw_reference_frame_pose(self, kin):
        """Reference frame pose derived directly from the measured pelvis.

        Never override this. ``_compute_reference_frame_jacobian`` is built
        from the pelvis Jacobian, so any origin paired with it — the adjoint
        ``Ad_{Ce,Cr}`` in the EE twist and in the GAC damping term — must come
        from here, not from the overridable
        :meth:`_compute_reference_frame_pose`. Mixing a retargeted origin with
        the raw-pelvis Jacobian injects a spurious ``psi_dot x delta_p`` twist.

        Pose terms are safe either way: ``R_WR`` / ``p_WR`` cancel between the
        command and the measured EE pose, so retargeting the pose frame changes
        only the absolute ``arm_command`` observation.
        """
        R_WP = kin["pelvis"]["R"]
        p_WP = kin["pelvis"]["p"]

        if self.reference_frame == "base":
            return R_WP, p_WP

        # Heading yaw from projected forward axis: psi = atan2(f_y, f_x)
        f = R_WP[:, 0]  # forward axis in world (first column of R_WP)
        psi = np.arctan2(f[1], f[0])
        c, s = np.cos(psi), np.sin(psi)
        R_WR = np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ])

        if self.reference_frame == "heading":
            return R_WR, p_WP.copy()

        if self.reference_frame == "ground_heading":
            p_WR = p_WP.copy()
            p_WR[2] = 0.0
            return R_WR, p_WR

        raise ValueError(
            f"Unsupported reference_frame '{self.reference_frame}'. "
            f"Expected 'base', 'heading', or 'ground_heading'."
        )

    def _compute_reference_frame_jacobian(self, kin):
        """Compute the reference frame Jacobian, world-aligned at R origin."""
        if self._use_angular_base_jacobian:
            J_WP_Cp = kin["pelvis"]["J_full"]  # (6, 6+n_joints)
        else:
            J_WP_Cp = kin["pelvis"]["J"]  # (6, n_joints)

        if self.reference_frame == "base":
            return J_WP_Cp

        R_WP = kin["pelvis"]["R"]
        Jv_WP_Cp = J_WP_Cp[:3, :]
        Jw_WP_Cp = J_WP_Cp[3:, :]

        # Exact yaw-rate row: dot_psi = a^T @ omega_pelvis
        f = R_WP[:, 0]  # forward axis
        fx, fy, fz = f[0], f[1], f[2]
        d = max(fx * fx + fy * fy, 1e-8)
        a = np.array([-fz * fx / d, -fz * fy / d, 1.0])

        # J_psi = a^T @ Jw_WP_Cp: (ncols,)
        J_psi = a @ Jw_WP_Cp

        # Jw_WR_Cr = e_z @ J_psi: only z-row is nonzero
        Jw_WR_Cr = np.zeros_like(Jw_WP_Cp)
        Jw_WR_Cr[2, :] = J_psi

        if self.reference_frame == "heading":
            Jv_WR_Cr = Jv_WP_Cp
        else:  # ground_heading: zero out z-row
            Jv_WR_Cr = Jv_WP_Cp.copy()
            Jv_WR_Cr[2, :] = 0.0

        return np.vstack([Jv_WR_Cr, Jw_WR_Cr])

    def _commands_to_reference_frame(self, cmd_left, cmd_right, kin):
        """Transform EEF command targets into the active reference frame."""
        if self._use_world_frame and self.motion_clip_progressing:
            R_WR, p_WR = self._compute_reference_frame_pose(kin)
            g_WR_inv = np.eye(4)
            g_WR_inv[:3, :3] = R_WR.T
            g_WR_inv[:3, 3] = -R_WR.T @ p_WR
            cmd_left = g_WR_inv @ cmd_left
            cmd_right = g_WR_inv @ cmd_right
        return cmd_left, cmd_right

    def _refs_to_pelvis_frame(self, ref_left, ref_right, R_WP, p_WP):
        """Convert world-frame references to current pelvis frame (DEPRECATED).

        Use _commands_to_reference_frame(cmd_left, cmd_right, kin) instead.
        Kept for backward compatibility with subclasses that haven't been
        updated yet.
        """
        if self._use_world_frame and self.motion_clip_progressing:
            g_WP_inv = np.eye(4)
            g_WP_inv[:3, :3] = R_WP.T
            g_WP_inv[:3, 3] = -R_WP.T @ p_WP
            ref_left = g_WP_inv @ ref_left
            ref_right = g_WP_inv @ ref_right
        return ref_left, ref_right

    def _get_current_reference_eef_poses(self, mid: int):
        """Return reference left/right EEF 4x4 poses at motion index ``mid``.

        Before motion clip starts, returns default pelvis-frame hold poses
        (regardless of world_frame_ref mode). Once motion starts, returns
        the loaded reference frames from the .npz (which may be in world
        or pelvis frame depending on world_frame_ref).
        """
        if not self.motion_clip_progressing:
            left = DEFAULT_LEFT_EEF.copy()
            right = DEFAULT_RIGHT_EEF.copy()
            if self.reference_frame == "ground_heading":
                left[2, 3] += self._nominal_height
                right[2, 3] += self._nominal_height
            return left, right

        ref_left = self.ref_left_eef_pose[mid]
        ref_right = self.ref_right_eef_pose[mid]
        if ref_left.shape == (4, 4):
            return ref_left, ref_right
        left = DEFAULT_LEFT_EEF.copy()
        right = DEFAULT_RIGHT_EEF.copy()
        if self.reference_frame == "ground_heading":
            left[2, 3] += self._nominal_height
            right[2, 3] += self._nominal_height
        return left, right

    # ------------------------------------------------------------------
    # Height estimation (ground_heading mode without external localization)
    # ------------------------------------------------------------------

    def _estimate_base_height(self, dof_pos):
        """Estimate pelvis height above ground from leg FK.

        Runs a lightweight FK on the lower body to get each foot's position
        relative to the pelvis. The pelvis-to-foot z-distance (negated) gives
        a height candidate per leg.

        Two modes:
          - "max": pick max(h_left, h_right). The taller leg is more likely
            to be the stance leg (foot on ground). Robust during walking.
          - "closest": pick the candidate nearest to h_cmd (the height
            command or nominal). Selects the stance leg by proximity to the
            expected height.

        Falls back to nominal height if foot frames are unavailable.
        """
        if self._left_foot_frame_id is None or self._right_foot_frame_id is None:
            return self._get_height_command()

        # Run FK with identity base (pelvis at origin, no rotation) to get
        # foot positions in pelvis frame.
        base_pos_zero = np.zeros(3)
        root_ori_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
        dof_pos_pin = dof_pos[self.pinocchio_robot.real2pinocchio_index]
        q = np.concatenate([base_pos_zero, root_ori_xyzw, dof_pos_pin])

        model = self.pinocchio_robot.robot_model
        data = self.pinocchio_robot.robot_data
        pin.framesForwardKinematics(model, data, q)

        # Foot z in pelvis frame (negative = below pelvis)
        p_PF_left_z = data.oMf[self._left_foot_frame_id].translation[2]
        p_PF_right_z = data.oMf[self._right_foot_frame_id].translation[2]

        # Height candidates: distance from pelvis to foot (positive)
        h_left = -p_PF_left_z + self._foot_sole_offset
        h_right = -p_PF_right_z + self._foot_sole_offset

        h_cmd = self._get_height_command()

        if self._height_estimation_mode == "max":
            return max(h_left, h_right)
        else:  # "closest"
            if abs(h_left - h_cmd) < abs(h_right - h_cmd):
                return h_left
            return h_right

    def _get_height_command(self):
        """Return current height command, or nominal if not set."""
        if self._height_command is not None:
            return self._height_command
        return self._nominal_height

    # ------------------------------------------------------------------
    # Generalized velocity (angular base Jacobian mode)
    # ------------------------------------------------------------------

    def _build_qdot_full(self, state, dof_vel):
        """Build full generalized velocity for angular base Jacobian mode.

        Pinocchio's JointModelFreeFlyer expects body-frame velocity in
        columns 0:6, regardless of whether the Jacobian output uses
        LOCAL_WORLD_ALIGNED. Pinocchio internally applies R_WB to produce
        world-aligned output. So we pass ω_body directly (from IMU gyro).

        Returns:
            qdot_full: (6 + n_joints_pin,) = [0,0,0, ω_body, dof_vel_pin]
        """
        ang_vel_body = state["ang_vel"]
        dof_vel_pin = dof_vel[self.pinocchio_robot.real2pinocchio_index]
        return np.concatenate([np.zeros(3), ang_vel_body, dof_vel_pin])
