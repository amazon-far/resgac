"""BaseArmTrackingPolicy lifecycle, ONNX/Pinocchio loaders, state extraction.

Frame math lives in :mod:`.frames`; obs shaping in :mod:`.observation`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime
from loguru import logger
from termcolor import colored

from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.policies.base import BasePolicy
from holosoma_inference.policies.wbt import WholeBodyTrackingPolicy
from holosoma_inference.policies.wbt_utils import PinocchioRobot
from holosoma_inference.utils.math.quat import matrix_from_quat, quat_inverse, quat_to_rpy, rpy_to_quat

from .frames import (
    ISAAC_TO_MUJOCO,
    MUJOCO_ARM_INDICES,
    MUJOCO_LEFT_ARM,
    MUJOCO_RIGHT_ARM,
    MUJOCO_TO_ISAAC,
    DEFAULT_LEFT_EEF,
    DEFAULT_RIGHT_EEF,
    rotmat_to_quat_wxyz,
    _FramesMixin,
)
from .observation import _ObsMixin


class BaseArmTrackingPolicy(_ObsMixin, _FramesMixin, WholeBodyTrackingPolicy):
    """Shared base for arm-tracking policies (GAC, baseline, etc.).

    Handles ONNX loading, reference motion loading, Pinocchio setup,
    eval logging, lifecycle handlers, state management, and
    common observation-building primitives (via :class:`_ObsMixin`).

    Subclasses must implement:
        - ``rl_inference(robot_state_data)``
        - ``_build_observation(robot_state_data, **kwargs)``
    and may override ``_setup_policy_extra(meta)`` for variant-specific init.
    """

    # Subclasses can override this label for log messages.
    _policy_label: str = "arm tracking"

    def __init__(self, config: InferenceConfig):
        # Common mutable state
        self.tml_last_action = np.zeros(29)
        self.tml_motion_ticker = 0
        self.tml_heading_initialized = False
        self.tml_init_heading_inv_wxyz = None

        # World-frame reference handling
        self.world_frame_ref = getattr(config.task, "world_frame_ref", False)

        # Canonical initialized-frame transform and fixed IMU attitude alignment.
        self._init_root_pose = None  # initialized frame pose in external world
        self._init_root_pose_inv = None  # external world -> initialized frame
        self._imu_init_rot_inv = None  # raw IMU attitude -> initialized attitude
        self._imu_init_quat_wxyz = None
        self._external_init_pelvis_pose = None
        self._frame_init_timestamp = None
        self._frame_init_source = None
        self._use_world_frame = False

        # Reference frame for control: "base" (pelvis), "heading", "ground_heading"
        self.reference_frame = getattr(config.task, "reference_frame", "base")

        # Angular base Jacobian: when True, the heading/ground_heading Jacobian
        # and ee_body_twist include the floating-base angular velocity contribution.
        self._use_angular_base_jacobian = getattr(config.task, "use_angular_base_jacobian", False)

        # Height estimation for ground_heading (the pelvis z comes from leg FK).
        # Two strategies: "max" picks the taller leg FK candidate (more robust
        # during walking), "closest" picks the candidate nearest to h_cmd.
        self._height_estimation_mode = "max"  # "max" or "closest"
        self._height_command = getattr(config.task, "height_command", None)
        self._nominal_height = 0.73
        # Most recent leg-FK pelvis-height estimate (ground_heading, hardware),
        # cached for eval logging. None until first computed.
        self._last_legfk_height = None
        # Offset from ankle_roll_link frame to ground contact (sole thickness).
        # The FK gives pelvis-to-ankle distance; add this to get pelvis-to-ground.
        self._foot_sole_offset = 0.0343

        # -- Shared observation state --
        # Per-arm pose error [6]: body-frame [e_p(3), e_R(3)]
        self.pose_error = {"left": np.zeros(6), "right": np.zeros(6)}
        # Per-arm integral error [6]: leaky-integral with Gaussian gating
        self.integral_error = {"left": np.zeros(6), "right": np.zeros(6)}
        # Per-arm EE body-frame twist [6]: [v_lin(3), v_ang(3)]
        self.ee_body_twist_state = {"left": np.zeros(6), "right": np.zeros(6)}

        # Leaky-integral parameters (matching training-side controller_base.py)
        self.leaky_sigma = 0.1
        self.max_integral = 2.0
        self.integral_gate_width_pos = 0.015
        self.integral_gate_width_rot = 0.05

        # Allow subclass __init__ to set extra state before super().__init__
        # calls setup_policy.
        self._pre_super_init(config)

        self.enable_arm_action_scale_override = False

        # Sensor noise RNG (seeded for reproducibility in sim)
        self._sensor_noise_rng = np.random.default_rng(seed=42)

        # Simulator ground-truth pelvis pose (sim-to-sim only; see
        # _setup_sim_localization)
        self.sim_state_sub = None
        self._sim_pelvis_active = False
        self._sim_pos_init = None  # captured at policy start

        super().__init__(config)

    def _pre_super_init(self, config: InferenceConfig):
        """Hook for subclasses to set state before super().__init__."""

    # ====================================================================
    # Policy Setup
    # ====================================================================

    def setup_policy(self, model_path):
        """Load ONNX model, reference motion, Pinocchio, and loggers."""
        # Propagate is_sim flag
        if hasattr(self.interface, "is_sim"):
            self.interface.is_sim = getattr(self.config.task, "is_sim", False)

        # --- ONNX session ---
        self.onnx_policy_session = onnxruntime.InferenceSession(model_path)
        self.onnx_input_names = [inp.name for inp in self.onnx_policy_session.get_inputs()]
        self.onnx_output_names = [out.name for out in self.onnx_policy_session.get_outputs()]

        # --- Metadata (comma-separated strings) ---
        meta = self.onnx_policy_session.get_modelmeta().custom_metadata_map
        self._load_default_joint_pos(meta)
        self._load_action_scale(meta)

        # --- URDF / Pinocchio ---
        self._load_pinocchio(meta)
        self.dt = 1 / self.config.task.rl_rate

        # --- Reference motion ---
        self._load_reference_motion()

        # --- Pinocchio frame IDs ---
        self._setup_pinocchio_frames()

        # PD gains come from the robot config, not the ONNX metadata
        self.onnx_kp = None
        self.onnx_kd = None

        # --- Localization and optional logger ---
        self._setup_sim_localization()
        self._resolve_pelvis_localization()
        self._setup_eval_logger()

        # --- Optional dof_vel LPF ---
        self._setup_dof_vel_lpf()

        # Subclass-specific setup
        self._setup_policy_extra(meta)

        # Policy callable (BasePolicy compatibility)
        def policy_act(input_feed):
            return self.onnx_policy_session.run(None, input_feed)[0]

        self.policy = policy_act

    def _setup_policy_extra(self, meta: dict):
        """Hook for subclass-specific setup after common init."""

    # ====================================================================
    # Inference template hooks (chainable via super() — no-op by default)
    # ====================================================================

    def _post_inference_hook(self, action_mujoco_raw):
        """Called after ONNX, before action shaping/merge.

        Mixins use this to advance per-tick state derived from the raw action
        (e.g. ActionHistoryMixin shifts ``_prev_raw_action`` here).
        """

    def _post_tick_hook(self):
        """Called at the very end of ``rl_inference``.

        Mixins use this to update tick-end state and emit logging that
        depends on the full inference pass (e.g. LocomotionMixin advances
        the phase clock and prints velocity commands).
        """

    # ====================================================================
    # Setup helpers (private)
    # ====================================================================

    def _load_default_joint_pos(self, meta: dict):
        if "default_joint_pos" in meta:
            isaac = np.array([float(x) for x in meta["default_joint_pos"].split(",")])
            self.tml_default_pos_isaac = isaac
            self.tml_default_pos_mujoco = isaac[ISAAC_TO_MUJOCO]
        else:
            self.tml_default_pos_mujoco = np.array(self.config.robot.default_dof_angles, dtype=np.float64)
            # Fix: override shoulder_roll defaults to match training config
            # Training uses 0.8/-0.8, inference robot config has 0.2/-0.2
            self.tml_default_pos_mujoco[MUJOCO_LEFT_ARM[1]] = 0.8  # left_shoulder_roll
            self.tml_default_pos_mujoco[MUJOCO_RIGHT_ARM[1]] = -0.8  # right_shoulder_roll
            self.tml_default_pos_isaac = self.tml_default_pos_mujoco[MUJOCO_TO_ISAAC]
            logger.warning(
                "ONNX metadata missing 'default_joint_pos'; "
                "using robot config default_dof_angles (with shoulder_roll fix)"
            )

    def _load_action_scale(self, meta: dict):
        if "action_scale" in meta:
            raw = np.array([float(x) for x in meta["action_scale"].split(",")])
            if len(raw) != 29:
                raw = np.ones(29) * raw
            self.tml_action_scale_mujoco = raw[ISAAC_TO_MUJOCO]
        else:
            self.tml_action_scale_mujoco = np.ones(29) * 0.25
            logger.warning("ONNX metadata missing 'action_scale'; defaulting to 0.25")

        # Override arm action_scale to 1.0 (matching arm_action_scale_override
        # in training ActionManagerCfg). The global 0.25 is tuned for leg PD
        # stability; arms use 1.0 so that arm_residual_scale can stay smaller.
        if self.enable_arm_action_scale_override:
            self.tml_action_scale_mujoco[MUJOCO_ARM_INDICES] = 1.0

    def _load_pinocchio(self, meta: dict):
        urdf_path = getattr(self.config.task, "robot_urdf_path", "")
        if urdf_path and Path(urdf_path).is_file():
            with open(urdf_path, "r", encoding="utf-8") as f:
                robot_urdf_text = f.read()
            logger.info(f"Loaded robot URDF from task config path: {urdf_path}")
        else:
            robot_urdf_text = meta.get("robot_urdf", "")
            if not robot_urdf_text:
                raise ValueError(
                    "No URDF available: 'robot_urdf_path' in task config is "
                    "empty/missing, and ONNX metadata has no 'robot_urdf' key"
                )
            logger.info("Loaded robot URDF from ONNX model metadata")
        self.pinocchio_robot = PinocchioRobot(self.config.robot, robot_urdf_text)

    def _load_reference_motion(self):
        ref_motion_path = self.config.task.ref_motion_path
        if not ref_motion_path:
            raise ValueError("task.ref_motion_path must be provided for arm tracking")

        self.ref_motion = np.load(ref_motion_path)
        self.motion_length = self.ref_motion["joint_pos"].shape[0]
        self.ref_q_pos = self.ref_motion["joint_pos"].copy()  # [T, 29] Isaac order
        self.ref_q_vel = self.ref_motion["joint_vel"].copy()  # [T, 29] Isaac order
        self.ref_anchor_poses = self.ref_motion["body_pos_w"][:, 0].copy()
        self.ref_anchor_orns_wxyz = self.ref_motion["body_quat_w"][:, 0].copy()

        # EEF reference poses (default to hold poses if absent)
        self.ref_left_eef_pose = np.tile(DEFAULT_LEFT_EEF, (self.motion_length, 1, 1))
        self.ref_right_eef_pose = np.tile(DEFAULT_RIGHT_EEF, (self.motion_length, 1, 1))
        if "left_eef_pose" in self.ref_motion:
            self.ref_left_eef_pose = self.ref_motion["left_eef_pose"].copy()
        if "right_eef_pose" in self.ref_motion:
            self.ref_right_eef_pose = self.ref_motion["right_eef_pose"].copy()

        logger.info(f"Reference motion loaded: {self.motion_length} frames from {ref_motion_path}")

        # Frame compatibility check: detect mismatch between trajectory frame
        # and policy reference frame. (base, heading) trajectories are
        # interchangeable, but ground_heading is incompatible with the others.
        traj_is_ground_heading = "ground_heading" in Path(ref_motion_path).stem
        policy_is_ground_heading = self.reference_frame == "ground_heading"
        if traj_is_ground_heading and not policy_is_ground_heading:
            logger.warning(
                "\n" + "!" * 70 + "\n"
                f"  FRAME MISMATCH: Trajectory '{Path(ref_motion_path).name}' "
                f"appears to be in ground_heading frame,\n"
                f"  but policy reference_frame='{self.reference_frame}'. "
                f"EEF commands will have wrong z!\n" + "!" * 70
            )
        elif not traj_is_ground_heading and policy_is_ground_heading:
            logger.warning(
                "\n" + "!" * 70 + "\n"
                f"  FRAME MISMATCH: Trajectory '{Path(ref_motion_path).name}' "
                f"appears to be in pelvis/heading frame,\n"
                f"  but policy reference_frame='ground_heading'. "
                f"EEF commands will have wrong z!\n" + "!" * 70
            )

        # Initial reference heading
        self.ref_init_root_pos = self.ref_anchor_poses[0].copy()
        self.ref_init_root_pos[2] = 0.0
        _, _, ref_yaw = quat_to_rpy(self.ref_anchor_orns_wxyz[0])
        ref_heading_quat_wxyz = rpy_to_quat((0, 0, ref_yaw)).reshape(1, 4)
        self.ref_init_heading_inv_wxyz = quat_inverse(ref_heading_quat_wxyz)

        # First-frame joint positions for init target (Mujoco order)
        self.tml_init_q_mujoco = self.ref_q_pos[0, ISAAC_TO_MUJOCO]

        # Dummy values so WholeBodyTrackingPolicy._capture_policy_state doesn't crash
        self.motion_command_0 = np.zeros((1, 58))
        self.ref_quat_xyzw_0 = np.zeros((1, 4))
        self.motion_command_t = self.motion_command_0.copy()
        self.ref_quat_xyzw_t = self.ref_quat_xyzw_0.copy()

    def _setup_pinocchio_frames(self):
        self.pinocchio2real_index = np.argsort(self.pinocchio_robot.real2pinocchio_index)
        self._r2p = np.asarray(self.pinocchio_robot.real2pinocchio_index)
        self.pinocchio_left_arm = self._r2p[MUJOCO_LEFT_ARM]
        self.pinocchio_right_arm = self._r2p[MUJOCO_RIGHT_ARM]

        model = self.pinocchio_robot.robot_model
        nframes = model.nframes
        self.pelvis_frame_id = model.getFrameId("pelvis")
        self.left_ee_frame_id = model.getFrameId("left_wrist_yaw_link")
        self.right_ee_frame_id = model.getFrameId("right_wrist_yaw_link")

        for name, fid in [
            ("pelvis", self.pelvis_frame_id),
            ("left_wrist_yaw_link", self.left_ee_frame_id),
            ("right_wrist_yaw_link", self.right_ee_frame_id),
        ]:
            if fid >= nframes:
                raise ValueError(f"Frame '{name}' not found in the Pinocchio model")

        # Foot frames for leg-FK height estimation (ground_heading).
        # Try ankle_roll_link first (G1), fall back gracefully.
        self._left_foot_frame_id = None
        self._right_foot_frame_id = None
        for left_name in ("left_ankle_roll_link", "left_foot_link", "left_foot_contact_point"):
            fid = model.getFrameId(left_name)
            if fid < nframes:
                self._left_foot_frame_id = fid
                break
        for right_name in ("right_ankle_roll_link", "right_foot_link", "right_foot_contact_point"):
            fid = model.getFrameId(right_name)
            if fid < nframes:
                self._right_foot_frame_id = fid
                break

    def _setup_sim_localization(self):
        """Subscribe to the simulator's ground-truth pelvis pose channel.

        The channel only exists in sim-to-sim (published by the holosoma MuJoCo
        bridge), so on the real robot the source never becomes available.

        Guard: ``is_sim=True`` without that channel means inference is not
        connected to a simulator - most likely the flag was left on for the
        real robot - so refuse to start rather than run with sim-only
        assumptions on hardware.
        """
        if self.sim_state_sub is None:
            from loco_arm_tracking_inference.sim_localization import SimStateSub

            port = getattr(self.config.task, "sim_state_port", 5557)
            self.sim_state_sub = SimStateSub(port=port)
            self.sim_state_sub.start()
        if getattr(self.config.task, "is_sim", False) and not self.sim_state_sub.wait_for_pose(timeout_s=2.0):
            raise RuntimeError(
                "is_sim=True but no simulator detected: no ground-truth state on "
                f"port {self.sim_state_sub.port} within 2 s. Are you on the real robot? "
                "Remove --task.is-sim. In sim-to-sim, start the "
                "MuJoCo sim first."
            )

    def _resolve_pelvis_localization(self):
        """Decide which localization source drives pelvis feedback.

        Uses task.pelvis_localization config:
            "auto"       — sim if its state is arriving, else none
            "sim"        — force the simulator's ground-truth pelvis pose
            "none"       — disabled

        Without a source, the IMU defines the initialized frame and the pelvis
        height comes from leg FK, as on the real robot.
        """
        mode = getattr(self.config.task, "pelvis_localization", "auto")
        sim_avail = self.sim_state_sub is not None and self.sim_state_sub.has_recent_pose()

        self._sim_pelvis_active = False
        if mode == "sim":
            if not sim_avail:
                raise ValueError(
                    "pelvis_localization='sim' but no simulator state is arriving "
                    f"on port {getattr(self.config.task, 'sim_state_port', 5557)}. "
                    "Is the MuJoCo sim running?"
                )
            self._sim_pelvis_active = True
        elif mode != "none":
            # "auto": sim > none
            self._sim_pelvis_active = sim_avail

        if self._sim_pelvis_active:
            logger.info("Pelvis localization: simulator ground truth (active)")
        else:
            logger.info("Pelvis localization: none")

    def _setup_eval_logger(self):
        if getattr(self.config.task, "enable_eval_logging", False):
            try:
                from loco_arm_tracking_inference.eval_logger import EvalLogger

                self.eval_logger = EvalLogger(
                    interface=self.interface,
                    urdf_path=getattr(self.config.task, "robot_urdf_path", ""),
                    is_sim=getattr(self.config.task, "is_sim", False),
                )
            except Exception as e:
                logger.warning(f"EvalLogger not available ({e}), continuing without eval logging")
                self.eval_logger = None
        else:
            self.eval_logger = None

    def _setup_dof_vel_lpf(self):
        """Initialize EMA low-pass filter for dof_vel observation."""
        self._use_dof_vel_lpf = getattr(self.config.task, "dof_vel_lpf", False)
        if self._use_dof_vel_lpf:
            control_dt = 1.0 / self.config.task.rl_rate
            fc = getattr(self.config.task, "dof_vel_lpf_cutoff", 12.5)
            alpha = control_dt / (control_dt + 1.0 / (2.0 * np.pi * fc))
            torso_only = getattr(self.config.task, "dof_vel_lpf_torso_only", False)
            if torso_only:
                # Only filter torso (indices 12,13,14); others pass through
                self._dof_vel_lpf_alpha = np.ones(self.num_dofs, dtype=np.float32)
                self._dof_vel_lpf_alpha[12:15] = alpha
            else:
                self._dof_vel_lpf_alpha = np.full(self.num_dofs, alpha, dtype=np.float32)
            self._dof_vel_lpf_prev = np.zeros(self.num_dofs, dtype=np.float32)
            tag = " (torso only)" if torso_only else ""
            print(f"Using dof_vel_lpf (cutoff={fc} Hz, alpha={alpha:.4f}){tag}")

    # ====================================================================
    # Robot state extraction (uses FK + reference frame mixin transparently)
    # ====================================================================

    def _extract_robot_state(self, robot_state_data):
        """Extract and preprocess base pose, joint pos/vel, angular vel.

        Returns a dict with keys: base_pos, base_quat_wxyz, dof_pos,
        ang_vel, dof_vel.

        IMU orientation is transformed by the fixed yaw alignment captured at
        policy start. With the simulator's ground-truth pelvis pose (sim-to-sim
        only), the pelvis position is transformed into the same initialized
        frame.
        """
        base_pos = robot_state_data[0, :3].copy()
        if np.allclose(base_pos, 0.0):
            base_pos = np.array([0, 0, 0.8], dtype=np.float32)

        base_quat_wxyz = robot_state_data[0, 3:7]

        # Apply the fixed raw-IMU-to-initialized-frame attitude alignment.
        if self._imu_init_rot_inv is not None:
            R_base = matrix_from_quat(base_quat_wxyz.reshape(1, 4))[0]
            R_in_init = self._imu_init_rot_inv @ R_base
            base_quat_wxyz = rotmat_to_quat_wxyz(R_in_init)

        # Compute base_pos from the simulator's ground truth when active:
        # transform the world position into the init-heading reference frame.
        if self._sim_pelvis_active and self._init_root_pose_inv is not None and self._sim_pos_init is not None:
            sim_pose = self.sim_state_sub.get_pelvis_pose()
            if sim_pose is not None:
                p_sim_h = np.array([*sim_pose[:3, 3], 1.0])
                base_pos = (self._init_root_pose_inv @ p_sim_h)[:3]
            else:
                base_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        elif self._use_world_frame and self._init_root_pose_inv is not None:
            # world_frame_ref without external localization
            base_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)

        n = self.num_dofs
        dof_pos = robot_state_data[0, 7 : 7 + n]
        ang_vel = robot_state_data[0, 7 + n + 3 : 7 + n + 6]  # body frame
        dof_vel = robot_state_data[0, 7 + n + 6 : 7 + n + 6 + n]

        # For ground_heading, base_pos[2] must reflect actual pelvis height
        # above ground. It comes from leg FK, as on the real robot, unless
        # is_sim keeps the simulator's true z.
        is_sim = getattr(self.config.task, "is_sim", False)
        if self.reference_frame == "ground_heading" and not is_sim:
            self._last_legfk_height = float(self._estimate_base_height(dof_pos))
            base_pos[2] = self._last_legfk_height

        return dict(base_pos=base_pos, base_quat_wxyz=base_quat_wxyz, dof_pos=dof_pos, ang_vel=ang_vel, dof_vel=dof_vel)

    # ====================================================================
    # Init root pose
    # ====================================================================

    def _capture_init_root_pose(self, robot_state_data):
        """Capture the canonical initialized frame and IMU attitude alignment.

        With the simulator's ground-truth pelvis pose (sim-to-sim), its XY and
        yaw define the initialized frame. Otherwise (the real robot) the IMU
        yaw is zeroed at policy start. Either way the high-rate IMU remains the
        runtime attitude source.

        Two yaw references are used and must NOT be conflated:

        - ``R_external_yaw`` — yaw of the *position* frame, from the simulator
          pose when available, else the IMU. It is paired with that XY
          reading, so ``_init_root_pose`` transforms world positions into the
          init-heading frame self-consistently.
        - ``R_imu_yaw`` — yaw used to zero the *attitude*. Runtime attitude is
          read from the IMU each tick as ``R_in_init = _imu_init_rot_inv @
          R_base_IMU``, so this zeroing rotation must be built from the IMU's
          OWN init yaw; any other yaw leaves a heading offset at t0 that the
          PD controller "corrects" by turning the robot.

        Only XY + yaw feed the position frame; roll/pitch (and thus
        projected_gravity) come purely from the IMU.
        """
        if self._init_root_pose is not None:
            return

        self._sim_pos_init = None
        init_pose_from_external = None
        source_name = "IMU"

        if self._sim_pelvis_active:
            sim_pose = self.sim_state_sub.get_pelvis_pose()
            if sim_pose is not None:
                init_pose_from_external = sim_pose.copy()
                self._sim_pos_init = sim_pose[:3, 3].copy()
                source_name = "sim"
            else:
                logger.warning("sim localization active but the pose is stale; falling back to IMU init")

        imu_init_quat = robot_state_data[0, 3:7].copy()

        if init_pose_from_external is not None:
            init_translation = np.zeros(3)
            init_translation[:2] = init_pose_from_external[:2, 3]
            R_external_init = init_pose_from_external[:3, :3]
            init_yaw = np.arctan2(R_external_init[1, 0], R_external_init[0, 0])
        else:
            init_translation = np.zeros(3)
            _, _, init_yaw = quat_to_rpy(imu_init_quat)

        # Yaw of the position frame: the simulator's when available, else the
        # IMU's (see the docstring).
        R_external_yaw = matrix_from_quat(rpy_to_quat((0, 0, init_yaw)).reshape(1, 4))[0]

        self._init_root_pose = np.eye(4)
        self._init_root_pose[:3, :3] = R_external_yaw
        self._init_root_pose[:3, 3] = init_translation
        self._init_root_pose_inv = np.eye(4)
        self._init_root_pose_inv[:3, :3] = R_external_yaw.T
        self._init_root_pose_inv[:3, 3] = -R_external_yaw.T @ init_translation

        # Attitude-zeroing uses a PURE-YAW rotation built from the IMU's OWN
        # init yaw (see the docstring): a pure-yaw rotation never changes the
        # body-frame gravity vector, so the IMU stays the sole roll/pitch source.
        _, _, imu_init_yaw = quat_to_rpy(imu_init_quat)
        R_imu_yaw = matrix_from_quat(rpy_to_quat((0, 0, imu_init_yaw)).reshape(1, 4))[0]
        self._imu_init_rot_inv = R_imu_yaw.T

        self._imu_init_quat_wxyz = imu_init_quat
        self._external_init_pelvis_pose = (
            init_pose_from_external.copy() if init_pose_from_external is not None else None
        )
        self._frame_init_timestamp = time.time()
        self._frame_init_source = source_name

        logger.info(
            f"Captured init frame: xy=[{init_translation[0]:.3f}, "
            f"{init_translation[1]:.3f}], yaw={np.degrees(init_yaw):.2f} deg "
            f"(source: {source_name}); IMU attitude aligned to this frame"
        )

    # ====================================================================
    # Init target / obs buffer
    # ====================================================================

    def get_init_target(self, robot_state_data):
        """Interpolate toward first frame of the reference motion."""
        dof_pos = robot_state_data[:, 7 : 7 + self.num_dofs]
        if self.get_ready_state:
            target = self.tml_init_q_mujoco.reshape(1, -1)
            q_target = dof_pos + (target - dof_pos) * (self.init_count / 500)
            self.init_count += 1
            return q_target
        return dof_pos

    def get_current_obs_buffer_dict(self, robot_state_data):
        """Provide observation buffer for BasePolicy compatibility.

        Not used during normal inference (obs are built directly), but
        needed if prepare_obs_for_rl is ever called outside rl_inference.
        Subclasses may extend this.
        """
        n = self.num_dofs
        d = {}
        d["arm_command"] = np.zeros((1, 18))
        d["ee_error_pose"] = np.zeros((1, 18))
        d["base_pos"] = robot_state_data[:, :3]
        d["base_rot6d"] = np.zeros((1, 6))
        d["projected_gravity"] = np.zeros((1, 3))
        d["base_ang_vel"] = robot_state_data[:, 7 + n + 3 : 7 + n + 6]
        d["dof_pos_relative"] = robot_state_data[:, 7 : 7 + n] - self.tml_default_pos_mujoco
        d["dof_vel"] = robot_state_data[:, 7 + n + 6 : 7 + n + 6 + n]
        d["last_action"] = self.tml_last_action.reshape(1, -1)
        return d

    # ====================================================================
    # Lifecycle handlers
    # ====================================================================

    def _handle_start_policy(self):
        BasePolicy._handle_start_policy(self)
        self._stiff_hold_active = False
        self.tml_heading_initialized = False
        self._init_root_pose = None
        self._init_root_pose_inv = None
        self._imu_init_rot_inv = None
        self._imu_init_quat_wxyz = None
        self._external_init_pelvis_pose = None
        self._frame_init_timestamp = None
        self._frame_init_source = None
        self._sim_pos_init = None
        self._use_world_frame = False
        self._reset_shared_obs_state()
        self._resolve_pelvis_localization()
        # Recreate the eval logger if a previous stop saved and released it.
        if self.eval_logger is None:
            self._setup_eval_logger()

        # Capture the canonical frame at policy start: the simulator pose
        # defines its XY/yaw when available, otherwise the IMU yaw is zeroed.
        robot_state = self.interface.get_low_state()
        self._capture_init_root_pose(robot_state)
        if self.world_frame_ref:
            self._use_world_frame = True

        # Debug: show what _extract_robot_state produces at policy start
        state = self._extract_robot_state(robot_state)
        w, x, y, z = state["base_quat_wxyz"]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        loc_src = "sim" if self._sim_pelvis_active else "none"
        logger.info(
            f"[frame-check] base_pos=({state['base_pos'][0]:+.3f}, "
            f"{state['base_pos'][1]:+.3f}, {state['base_pos'][2]:+.3f}) "
            f"yaw={np.degrees(yaw):+.1f}° "
            f"localization={loc_src}"
        )

    def _handle_stop_policy(self):
        if self.eval_logger:
            try:
                save_path = f"{self.config.task.eval_log_dir}/eval_{int(time.time())}.npz"
                self.eval_logger.save(save_path)
                logger.info(f"Eval log saved to {save_path}")
            except Exception as e:
                logger.warning(f"Eval log save failed: {e}")
            self.eval_logger = None
        self.use_policy_action = False
        self.get_ready_state = False
        self._stiff_hold_active = True
        self.motion_clip_progressing = False
        self.timestep_util.reset(start_timestep=0)
        self.curr_motion_timestep = self.timestep_util.timestep
        self.tml_motion_ticker = 0
        self.tml_last_action = np.zeros(29)
        self.tml_heading_initialized = False
        self._init_root_pose = None
        self._init_root_pose_inv = None
        self._imu_init_rot_inv = None
        self._imu_init_quat_wxyz = None
        self._external_init_pelvis_pose = None
        self._frame_init_timestamp = None
        self._frame_init_source = None
        self._sim_pos_init = None
        self._use_world_frame = False
        self._reset_shared_obs_state()
        if hasattr(self.interface, "no_action"):
            self.interface.no_action = 0
        self.logger.info(colored(f"{self._policy_label} stopped, entering stiff hold", "yellow"))

    def _handle_start_motion_clip(self):
        self._reset_shared_obs_state()
        super()._handle_start_motion_clip()
        self.tml_motion_ticker = 0

    def handle_keyboard_button(self, keycode):
        if keycode == "h":
            self._handle_halt()
        else:
            super().handle_keyboard_button(keycode)

    def _handle_halt(self):
        """Halt motion clip while keeping the policy active for balancing."""
        self.motion_clip_progressing = False
        self._use_world_frame = False
        self.timestep_util.reset(start_timestep=self.config.task.motion_start_timestep)
        self.curr_motion_timestep = self.timestep_util.timestep
        self.tml_motion_ticker = self.curr_motion_timestep
        self.logger.info(colored("HALT: policy active, holding at init pose", "yellow"))

    # ====================================================================
    # Logging helpers
    # ====================================================================

    def _record_eef_extras(self, ref_left, ref_right):
        """Record eval-logger extras for EEF commands."""
        extras = {
            "left_eef_command_pos": ref_left[:3, 3],
            "left_eef_command_rot": ref_left[:3, :3].flatten(),
            "right_eef_command_pos": ref_right[:3, 3],
            "right_eef_command_rot": ref_right[:3, :3].flatten(),
            "last_action": getattr(self, "last_residual_policy_action", self.tml_last_action).copy(),
            "scaled_policy_action": self.scaled_policy_action.flatten().copy(),
        }
        # Repeat immutable initialization metadata per sample so either logger
        # can serialize a self-contained archive for exact frame reproduction.
        if self._init_root_pose is not None:
            extras["init_root_pose"] = self._init_root_pose.copy()
            extras["init_root_pose_inv"] = self._init_root_pose_inv.copy()
        if self._imu_init_quat_wxyz is not None:
            extras["imu_init_quat_wxyz"] = self._imu_init_quat_wxyz.copy()
        if self._imu_init_rot_inv is not None:
            extras["imu_to_initialized_rot"] = self._imu_init_rot_inv.copy()
        if self._external_init_pelvis_pose is not None:
            extras["external_init_pelvis_pose"] = self._external_init_pelvis_pose.copy()
        if self._frame_init_timestamp is not None:
            extras["frame_init_timestamp"] = np.array(self._frame_init_timestamp, dtype=np.float64)
        source_codes = {"IMU": 0, "sim": 3}
        extras["frame_init_source"] = np.array(source_codes.get(self._frame_init_source, -1), dtype=np.int8)
        # Leg-FK pelvis-height estimate (ground_heading, hardware).
        if self._last_legfk_height is not None:
            extras["pelvis_z_legfk"] = np.array(self._last_legfk_height, dtype=np.float64)
        # GAC-specific: controller arm command (14,) — not present in baseline
        controller_cmd = getattr(self, "last_controller_arm_cmd", None)
        if controller_cmd is not None:
            extras["controller_arm_joint_command"] = controller_cmd.copy()
        # Motor torque from SDK (tau_est)
        if hasattr(self.interface, "get_torques"):
            try:
                tau = self.interface.get_torques()
                extras["joint_torque"] = tau
            except Exception as e:
                print(f"[torque] get_torques() failed: {e}")
        else:
            print(
                f"[torque] interface has no get_torques method. type={type(self.interface).__name__}, file={type(self.interface).__module__}"
            )

        # Compute actual EEF poses in the reference frame (not pelvis frame)
        # so that logged FK data is directly comparable to logged commands.
        kin = getattr(self, "_cached_kin", None)
        if kin is not None:
            R_WP = kin["pelvis"]["R"]
            p_WP = kin["pelvis"]["p"]
            R_WR, p_WR = self._compute_reference_frame_pose(kin)
            for side, key_prefix in [("left", "fk_left_eef"), ("right", "fk_right_eef")]:
                p_WE = kin[side]["p"]
                R_WE = kin[side]["R"]
                # EEF in pelvis frame (standard FK output)
                extras[f"{key_prefix}_pos"] = (R_WP.T @ (p_WE - p_WP)).copy()
                extras[f"{key_prefix}_rot"] = (R_WP.T @ R_WE).flatten()
                # EEF in reference frame (directly comparable to commands)
                extras[f"ref_{key_prefix}_pos"] = (R_WR.T @ (p_WE - p_WR)).copy()
                extras[f"ref_{key_prefix}_rot"] = (R_WR.T @ R_WE).flatten()

        if self.eval_logger:
            self.eval_logger.record(extras=extras)

    # ====================================================================
    # Policy state (multi-slot support)
    # ====================================================================

    def _capture_policy_state(self):
        state = BasePolicy._capture_policy_state(self)
        state.update(
            {
                "tml_default_pos_isaac": self.tml_default_pos_isaac.copy(),
                "tml_default_pos_mujoco": self.tml_default_pos_mujoco.copy(),
                "tml_action_scale_mujoco": self.tml_action_scale_mujoco.copy(),
                "ref_motion": self.ref_motion,
                "motion_length": self.motion_length,
                "ref_q_pos": self.ref_q_pos,
                "ref_q_vel": self.ref_q_vel,
                "ref_anchor_poses": self.ref_anchor_poses,
                "ref_anchor_orns_wxyz": self.ref_anchor_orns_wxyz,
                "ref_init_root_pos": self.ref_init_root_pos.copy(),
                "ref_init_heading_inv_wxyz": self.ref_init_heading_inv_wxyz.copy(),
                "tml_init_q_mujoco": self.tml_init_q_mujoco.copy(),
                "motion_command_0": np.zeros((1, 58)),
                "ref_quat_xyzw_0": np.zeros((1, 4)),
                "integral_error_left": self.integral_error["left"].copy(),
                "integral_error_right": self.integral_error["right"].copy(),
            }
        )
        return state

    def _restore_policy_state(self, state):
        BasePolicy._restore_policy_state(self, state)
        self.tml_default_pos_isaac = state["tml_default_pos_isaac"].copy()
        self.tml_default_pos_mujoco = state["tml_default_pos_mujoco"].copy()
        self.tml_action_scale_mujoco = state["tml_action_scale_mujoco"].copy()
        self.ref_motion = state["ref_motion"]
        self.motion_length = state["motion_length"]
        self.ref_q_pos = state["ref_q_pos"]
        self.ref_q_vel = state["ref_q_vel"]
        self.ref_anchor_poses = state["ref_anchor_poses"]
        self.ref_anchor_orns_wxyz = state["ref_anchor_orns_wxyz"]
        self.ref_init_root_pos = state["ref_init_root_pos"].copy()
        self.ref_init_heading_inv_wxyz = state["ref_init_heading_inv_wxyz"].copy()
        self.tml_init_q_mujoco = state["tml_init_q_mujoco"].copy()
        self.motion_command_0 = np.zeros((1, 58))
        self.ref_quat_xyzw_0 = np.zeros((1, 4))
        self.motion_command_t = self.motion_command_0.copy()
        self.ref_quat_xyzw_t = self.ref_quat_xyzw_0.copy()

        # Restore integral error if present, otherwise reset
        if "integral_error_left" in state:
            self.integral_error["left"][:] = state["integral_error_left"]
            self.integral_error["right"][:] = state["integral_error_right"]
        else:
            self._reset_shared_obs_state()

        # Reset runtime state
        self.motion_clip_progressing = False
        self.timestep_util.reset(start_timestep=0)
        self.curr_motion_timestep = self.timestep_util.timestep
        self.tml_motion_ticker = 0
        self._stiff_hold_active = True
        self.tml_last_action = np.zeros(29)
        self.tml_heading_initialized = False
        self._use_world_frame = False
        self._init_root_pose = None
        self._init_root_pose_inv = None
        self._imu_init_rot_inv = None
        self._imu_init_quat_wxyz = None
        self._external_init_pelvis_pose = None
        self._frame_init_timestamp = None
        self._frame_init_source = None
        self._sim_pos_init = None
        self.robot_yaw_offset = 0.0
        self._reset_shared_obs_state()
