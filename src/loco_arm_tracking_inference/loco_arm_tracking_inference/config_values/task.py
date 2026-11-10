"""Task configurations for the loco-arm tracking policies (v19, v19_fixed)."""

from dataclasses import replace
from pathlib import Path

from pydantic.dataclasses import dataclass

from holosoma_inference.config.config_types.task import TaskConfig

_BUNDLED_G1_URDF = str(Path(__file__).parent.parent / "urdf" / "g1_29dof.urdf")


@dataclass(frozen=True)
class LocoArmTrackingTaskConfig(TaskConfig):
    """Task config for the loco-arm tracking policies."""

    policy_type: str = ""
    """Policy type identifier for explicit selection (e.g. 'loco_arm_tracking_v19_fixed')."""

    ref_motion_path: str = ""
    """Path to the reference motion .npz file (EEF targets, joint reference)."""

    robot_urdf_path: str = _BUNDLED_G1_URDF
    """Path to robot URDF for Pinocchio FK. Falls back to ONNX metadata if empty."""

    pelvis_localization: str = "auto"
    """Which localization source drives pelvis feedback.

    Options:
        "auto"       — the simulator's ground truth if it is arriving, else none
        "sim"        — force the simulator's ground-truth pelvis pose (sim-to-sim only)
        "none"       — no external pelvis feedback

    The holosoma MuJoCo bridge publishes the true pelvis pose on
    ``sim_state_port``. Nothing publishes it on the real robot, so "auto" can
    never pick it there. The ground_heading arm-tracking policies do not need
    pelvis feedback.
    """

    sim_state_port: int = 5557
    """ZMQ port of the simulator's ground-truth pelvis pose channel."""

    enable_eval_logging: bool = False
    """Enable MuJoCo eval logging. When False, no EvalLogger is created."""

    eval_log_dir: str = "eval_logs"
    """Output directory for eval log .npz files."""

    world_frame_ref: bool = False
    """When True, EEF reference poses in the .npz are given in the world frame
    and will be converted to the pelvis frame at runtime."""

    is_sim: bool = False
    """Sim-only behaviour: skip leg-FK pelvis height in ground_heading frames and
    log foot GRF from the bridge. Inference refuses to start with is_sim=True
    unless the simulator's state channel is detected, so leaving it on for the
    real robot fails at startup instead of feeding sim-only assumptions."""

    sensor_noise: bool = False
    """Inject Gaussian sensor noise matching training domain randomization.

    When True, additive Gaussian noise is applied to raw observation signals
    *before* scaling (matching the training observation manager order).
    Noise levels default to training values but can be tuned individually."""

    sensor_noise_dof_pos: float = 0.002
    """Std-dev of noise on dof_pos_relative [rad] (before scale=1.0)."""

    sensor_noise_dof_vel: float = 0.02
    """Std-dev of noise on dof_vel [rad/s] (before scale=0.05)."""

    sensor_noise_ang_vel: float = 0.05
    """Std-dev of noise on base_ang_vel [rad/s] (before scale=0.25)."""

    sensor_noise_gravity: float = 0.005
    """Std-dev of noise on projected_gravity (before scale=1.0)."""

    use_angular_base_jacobian: bool = False
    """When True, the GAC controller and ee_body_twist observation use the
    full floating-base Jacobian (angular velocity columns). This makes the
    heading/ground_heading reference frame Jacobian non-trivial, enabling
    yaw-rate-aware velocity damping and twist computation.
    Requires models trained with the same flag (angj variants)."""

    action_lpf: bool = False
    """Apply low-pass filter to the action pipeline at execution time.

    When True, the raw action (legs + clipped/scaled arm residuals) is
    filtered before combining with the base controller, regardless of
    whether the policy was trained with LPF observations. This can reduce
    chattering on the real robot."""

    action_lpf_torso_only: bool = False
    """When True, action LPF is applied only to torso joints (waist_yaw,
    waist_roll, waist_pitch — indices 12, 13, 14). All other joints pass
    through unfiltered. Requires action_lpf=True to have effect."""

    action_lpf_cutoff_arms: float = 15.0
    """LPF cutoff frequency for arm joints (Hz)."""

    action_lpf_cutoff_torso: float = 12.5
    """LPF cutoff frequency for torso joints (Hz)."""

    action_lpf_cutoff_legs: float = 15.0
    """LPF cutoff frequency for leg joints (Hz)."""

    dof_vel_lpf: bool = False
    """Apply low-pass filter to dof_vel observation at execution time.

    When True, an EMA low-pass filter is applied to the raw joint
    velocities before scaling (dof_vel * 0.05). This smooths noisy
    velocity readings on real hardware without affecting the trained
    policy's action space. Leave it off in simulation."""

    dof_vel_lpf_torso_only: bool = False
    """When True, dof_vel LPF is applied only to torso joints (waist_yaw,
    waist_roll, waist_pitch — indices 12, 13, 14). All other joints pass
    through unfiltered. Requires dof_vel_lpf=True to have effect."""

    dof_vel_lpf_cutoff: float = 12.5
    """LPF cutoff frequency for dof_vel observation (Hz).

    Default 12.5 Hz — passes motion-relevant signals while attenuating
    high-frequency encoder noise at 50 Hz control rate."""

    reference_frame: str = "base"
    """Reference frame for EEF commands: 'base' (pelvis), 'heading'
    (yaw-only rotation, pelvis height), or 'ground_heading'
    (yaw-only rotation, z=0). Use 'heading' or 'ground_heading' for
    locomotion tasks where the robot turns while tracking."""

    gac_damping_ratio: float = 2.0
    """GAC task-space damping ratio used in K_d = 2*zeta*sqrt(K).

    Must be greater than zero and match training: the v19 line trains with
    ``action.gac.damping_ratio = 2.0``.
    """

    enable_lpf: bool = False
    """Convenience flag: when True, enables dof_vel_lpf, action_lpf, and
    action_lpf_torso_only in one shot (the real-world deployment preset).
    Individual flags can still override if set explicitly after."""

    def __post_init__(self):
        if self.enable_lpf:
            if not self.dof_vel_lpf:
                object.__setattr__(self, "dof_vel_lpf", True)
            if not self.action_lpf:
                object.__setattr__(self, "action_lpf", True)
            if not self.action_lpf_torso_only:
                object.__setattr__(self, "action_lpf_torso_only", True)


# =============================================================================
# Loco-arm tracking, ground_heading reference frame, angular base Jacobian
# =============================================================================

loco_arm_tracking_acc_height_ground_heading_angj = LocoArmTrackingTaskConfig(
    model_path="",
    policy_type="loco_arm_tracking_acc_height",
    rl_rate=50,
    policy_action_scale=1.0,
    use_phase=True,
    ref_motion_path="",
    reference_frame="ground_heading",
    use_angular_base_jacobian=True,
    # Seconds per gait cycle. Training samples it from [0.6, 1.5] s around a
    # nominal 1.0; 0.8 is the cadence these policies are deployed with.
    gait_period=0.8,
)

# v19: 204-D, trained with the angj GAC controller; kept for reference.
loco_arm_tracking_posture_ground_heading_angj = replace(
    loco_arm_tracking_acc_height_ground_heading_angj, policy_type="loco_arm_tracking_posture"
)

# v19_fixed: v19 with the raw a_{T-1}/a_{T-2} action history (204-D).
loco_arm_tracking_v19_fixed_ground_heading_angj = replace(
    loco_arm_tracking_acc_height_ground_heading_angj, policy_type="loco_arm_tracking_v19_fixed"
)
