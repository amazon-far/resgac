#!/usr/bin/env python3
"""Generate arm-tracking reference motion via joint sampling + Pinocchio FK.

Replicates the training ArmTrackingCommand sampling logic offline:
  1. Sample arm joint configs around default pose with per-joint weights
  2. Run FK to get EEF poses in pelvis frame
  3. Rejection-sample based on manipulability
  4. Interpolate between sampled waypoints for smooth trajectories

Shoulder roll defaults are set for T-pose (±1.57 rad) instead of the
original ±0.2 to avoid self-penetration.

Usage:
    python generate_arm_motion.py --num-waypoints 20 --frames-per-wp 50 --output arm_motion.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin
from defusedxml import ElementTree

# ── Joint ordering (Mujoco / real-robot) ────────────────────────────────
DOF_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

# Arm DOF indices in the 29-DOF Mujoco ordering
LEFT_ARM = list(range(15, 22))   # shoulder_pitch..wrist_yaw
RIGHT_ARM = list(range(22, 29))
ARM_INDICES = np.array(LEFT_ARM + RIGHT_ARM)

URDF_PATH = Path(__file__).parent.parent / "urdf" / "g1_29dof.urdf"

# Nominal pelvis height above ground, matching
# ``policies/base/policy.py`` (``self._nominal_height = 0.73``).
# Used to emit references directly in the ground_heading frame.
NOMINAL_HEIGHT = 0.73

# Default EEF hold poses in the *pelvis* frame, mirroring
# ``policies/base/frames.py`` (DEFAULT_LEFT_EEF / DEFAULT_RIGHT_EEF).
# The inference policy commands these during the safety prefix, adding
# NOMINAL_HEIGHT when reference_frame == "ground_heading".
DEFAULT_LEFT_EEF = np.eye(4)
DEFAULT_LEFT_EEF[:3, 3] = np.array([0.15, 0.20, 0.05])
DEFAULT_RIGHT_EEF = np.eye(4)
DEFAULT_RIGHT_EEF[:3, 3] = np.array([0.15, -0.20, 0.05])

# Default joint positions (full 29 DOF, Mujoco order)
DEFAULT_DOF_POS = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,   # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,   # right leg
    0.0, 0.0, 0.0,                            # waist
    0.2,  0.8,  0.0, 0.6, 0.0, 0.0, 0.0,    # left arm  (shoulder_roll = +0.8 for T-pose)
    0.2, -0.8,  0.0, 0.6, 0.0, 0.0, 0.0,    # right arm (shoulder_roll = -0.8 for T-pose)
])

# URDF joint limits for arm DOFs (from g1_29dof.urdf)
# Order: left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow,
#         left_wrist_roll, left_wrist_pitch, left_wrist_yaw,
#         right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow,
#         right_wrist_roll, right_wrist_pitch, right_wrist_yaw
ARM_LIMITS_LOWER = np.array([
    -3.0892,  0.0,    -2.6180, 0.0,    -1.6144, -1.0472, -1.6144,  # left (shoulder_roll clamped ≥0)
    -3.0892, -1.5882, -2.6180, 0.0,    -1.6144, -1.0472, -1.6144,  # right (shoulder_roll ≤0)
])
ARM_LIMITS_UPPER = np.array([
     2.6704,  2.2515,  2.6180, 2.0944,  1.6144,  1.0472,  1.6144,  # left
     2.6704,  0.0,     2.6180, 2.0944,  1.6144,  1.0472,  1.6144,  # right (shoulder_roll clamped ≤0)
])

# Per-joint sampling weight: wrist joints get 0.3, others get 0.7
WRIST_NAMES = {
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
}
ARM_DOF_NAMES = [DOF_NAMES[i] for i in ARM_INDICES]
JOINT_WEIGHTS = np.array([0.3 if n in WRIST_NAMES else 0.7 for n in ARM_DOF_NAMES])


def strip_visuals(urdf_text: str) -> str:
    root = ElementTree.fromstring(urdf_text)
    for parent in root.iter():
        for child in list(parent):
            if child.tag.split("}")[-1] in {"visual", "collision"}:
                parent.remove(child)
    xml = ElementTree.tostring(root, encoding="unicode")
    if not xml.lstrip().startswith("<?xml"):
        xml = '<?xml version="1.0"?>\n' + xml
    return xml


def build_pinocchio(urdf_path: Path):
    with open(urdf_path, "r") as f:
        urdf_text = f.read()
    model = pin.buildModelFromXML(strip_visuals(urdf_text), pin.JointModelFreeFlyer())
    data = model.createData()
    pin_names = [n for n in model.names if n not in ("universe", "root_joint")]
    real2pin = [pin_names.index(n) for n in DOF_NAMES]
    return model, data, real2pin


def compute_fk_pelvis_frame(model, data, real2pin, full_q):
    """Run FK and return left/right EEF pose (4x4) in pelvis frame."""
    dof_pin = full_q[real2pin]
    # Floating base: identity (pelvis at origin)
    base_pos = np.zeros(3)
    base_orn_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
    q = np.concatenate([base_pos, base_orn_xyzw, dof_pin])

    pin.framesForwardKinematics(model, data, q)

    pelvis_id = model.getFrameId("pelvis")
    left_id = model.getFrameId("left_wrist_yaw_link")
    right_id = model.getFrameId("right_wrist_yaw_link")

    p_P = data.oMf[pelvis_id].translation
    R_P = data.oMf[pelvis_id].rotation

    def to_pelvis(fid):
        p = data.oMf[fid].translation
        R = data.oMf[fid].rotation
        T = np.eye(4)
        T[:3, :3] = R_P.T @ R
        T[:3, 3] = R_P.T @ (p - p_P)
        return T

    return to_pelvis(left_id), to_pelvis(right_id)


def manipulability_score(arm_q, lower, upper):
    """Simple manipulability: min normalized distance from limits."""
    rng = upper - lower
    rng = np.maximum(rng, 1e-6)
    norm = (arm_q - lower) / rng
    return np.min(np.minimum(norm, 1.0 - norm))


def sample_arm_joints(rng: np.random.Generator, min_manip: float = 0.05):
    """Sample one feasible arm joint config (14 DOFs) with rejection."""
    default_arm = DEFAULT_DOF_POS[ARM_INDICES]
    dist_lo = default_arm - ARM_LIMITS_LOWER
    dist_hi = ARM_LIMITS_UPPER - default_arm
    half_range = np.minimum(dist_lo, dist_hi)

    for _ in range(200):
        u = rng.uniform(-1, 1, size=14)
        arm_q = default_arm + u * half_range * JOINT_WEIGHTS
        arm_q = np.clip(arm_q, ARM_LIMITS_LOWER, ARM_LIMITS_UPPER)
        if manipulability_score(arm_q, ARM_LIMITS_LOWER, ARM_LIMITS_UPPER) >= min_manip:
            return arm_q

    # Fallback: return default
    return default_arm.copy()


def _greedy_nearest_neighbor(waypoints: list[np.ndarray]) -> list[np.ndarray]:
    """Reorder waypoints via greedy nearest-neighbor (joint-space L2)."""
    remaining = list(range(len(waypoints)))
    order = [remaining.pop(0)]
    while remaining:
        last = waypoints[order[-1]]
        best_idx = min(remaining, key=lambda i: np.linalg.norm(waypoints[i] - last))
        remaining.remove(best_idx)
        order.append(best_idx)
    return [waypoints[i] for i in order]


def _subdivide_waypoints(waypoints: list[np.ndarray], max_step: float) -> list[np.ndarray]:
    """Insert intermediate waypoints so no consecutive pair exceeds max_step.

    The distance metric is the max absolute per-joint displacement (L-inf),
    matching the per-joint max_step semantics.
    """
    result = [waypoints[0]]
    for i in range(1, len(waypoints)):
        prev = waypoints[i - 1]
        curr = waypoints[i]
        linf = np.max(np.abs(curr - prev))
        if linf > max_step:
            n_segments = int(np.ceil(linf / max_step))
            for s in range(1, n_segments):
                alpha = s / n_segments
                result.append(prev + alpha * (curr - prev))
        result.append(curr)
    return result


def generate_motion(
    num_waypoints: int = 20,
    frames_per_wp: int = 50,
    seed: int = 42,
    smooth: bool = True,
    max_step: float | None = None,
):
    """Generate arm-tracking reference motion via random joint sampling.

    Returns dict with keys matching the inference .npz format.
    EEF poses are in the pelvis frame.

    If *smooth* is False the trajectory holds each sampled waypoint for
    *frames_per_wp* frames (step/piecewise-constant), skipping
    interpolation entirely.

    When *max_step* is set (radians), waypoints are first sampled from the
    full range for diversity, reordered via greedy nearest-neighbor for
    spatial coherence, then subdivided so no consecutive pair exceeds
    *max_step* per joint (L-inf).
    """
    rng = np.random.default_rng(seed)
    model, data, real2pin = build_pinocchio(URDF_PATH)

    # Safety prefix: 250 frames of default pose at the start
    SAFETY_FRAMES = 250
    _default_left = np.eye(4)
    _default_left[:3, 3] = np.array([0.15, 0.20, 0.05])
    _default_right = np.eye(4)
    _default_right[:3, 3] = np.array([0.15, -0.20, 0.05])

    # Sample waypoints from full range, then reorder + subdivide
    raw_waypoints = []
    for _ in range(num_waypoints + 1):  # +1 for interpolation endpoint
        raw_waypoints.append(sample_arm_joints(rng))

    # Greedy nearest-neighbor reordering for spatial coherence
    waypoint_arm_q = _greedy_nearest_neighbor(raw_waypoints)

    # Subdivide large jumps so no consecutive pair exceeds max_step
    if max_step is not None:
        waypoint_arm_q = _subdivide_waypoints(waypoint_arm_q, max_step)

    # Allocate arrays based on (possibly expanded) waypoint list
    num_segments = len(waypoint_arm_q) - 1
    motion_frames = num_segments * frames_per_wp
    total_frames = SAFETY_FRAMES + motion_frames
    joint_pos_all = np.zeros((total_frames, 29))
    left_eef_all = np.zeros((total_frames, 4, 4))
    right_eef_all = np.zeros((total_frames, 4, 4))

    # Fill safety prefix with default pose
    for i in range(SAFETY_FRAMES):
        joint_pos_all[i] = DEFAULT_DOF_POS.copy()
        left_eef_all[i] = _default_left.copy()
        right_eef_all[i] = _default_right.copy()

    frame = SAFETY_FRAMES
    for wp_idx in range(num_segments):
        q_start = waypoint_arm_q[wp_idx]
        q_end = waypoint_arm_q[wp_idx + 1]

        for t in range(frames_per_wp):
            if smooth:
                alpha = t / frames_per_wp
                # Smooth interpolation (cosine)
                alpha_smooth = 0.5 * (1.0 - np.cos(np.pi * alpha))
                arm_q = q_start + (q_end - q_start) * alpha_smooth
            else:
                # Hold the start waypoint for the entire segment
                arm_q = q_start.copy()

            full_q = DEFAULT_DOF_POS.copy()
            full_q[ARM_INDICES] = arm_q
            joint_pos_all[frame] = full_q

            # FK for EEF poses in pelvis frame
            left_T, right_T = compute_fk_pelvis_frame(model, data, real2pin, full_q)
            left_eef_all[frame] = left_T
            right_eef_all[frame] = right_T

            frame += 1

    # Finite-difference joint velocities
    dt = 1.0 / 50.0
    joint_vel_all = np.zeros_like(joint_pos_all)
    joint_vel_all[1:] = (joint_pos_all[1:] - joint_pos_all[:-1]) / dt

    # Pelvis at origin with identity orientation for all frames
    body_pos_w = np.zeros((total_frames, 1, 3))
    body_quat_w = np.zeros((total_frames, 1, 4))
    body_quat_w[:, 0, 0] = 1.0  # wxyz: w=1

    return {
        "joint_pos": joint_pos_all,
        "joint_vel": joint_vel_all,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "left_eef_pose": left_eef_all,
        "right_eef_pose": right_eef_all,
    }


def generate_square_motion(
    side_length: float = 0.10,
    frames_per_side: int = 100,
    num_loops: int = 1,
):
    """Generate a square EEF motion defined in the world frame.

    Both hands trace a square in the XZ plane (forward/up) around their
    initial positions.  The initial pose is held for 250 frames, then
    each side of the square is traversed with cosine interpolation.

    The pelvis is placed at the world origin with identity orientation,
    so the initial EEF world-frame positions coincide with the pelvis-frame
    defaults.

    Returns dict matching the inference .npz format (world-frame EEF poses).
    """
    SAFETY_FRAMES = 250
    SQUARE_CORNERS = 4
    sides_total = SQUARE_CORNERS * num_loops
    motion_frames = sides_total * frames_per_side
    total_frames = SAFETY_FRAMES + motion_frames

    # Pelvis pose in world frame
    pelvis_pos = np.array([0.0, 0.0, 0.8])

    # Initial EEF poses (world frame, identity rotation)
    # Pelvis-frame offsets + pelvis world position
    init_left = np.eye(4)
    init_left[:3, 3] = pelvis_pos + np.array([0.18, 0.20, 0.08])
    init_right = np.eye(4)
    init_right[:3, 3] = pelvis_pos + np.array([0.18, -0.20, 0.08])

    # Square corner offsets in YZ plane (dy, dz) relative to initial pos
    half = side_length / 2.0
    corner_offsets = np.array([
        [ half,  half],   # right-up
        [-half,  half],   # left-up
        [-half, -half],   # left-down
        [ half, -half],   # right-down
    ])

    def make_square_poses(init_pose, offsets):
        """Build [total_frames, 4, 4] trajectory for one hand."""
        poses = np.zeros((total_frames, 4, 4))
        # Safety prefix: hold initial pose
        for i in range(SAFETY_FRAMES):
            poses[i] = init_pose.copy()

        # Build corner targets
        corners = []
        for dy, dz in offsets:
            T = init_pose.copy()
            T[1, 3] += dy   # Y (lateral)
            T[2, 3] += dz   # Z (up)
            corners.append(T)

        frame = SAFETY_FRAMES
        for _ in range(num_loops):
            for side_idx in range(SQUARE_CORNERS):
                start = corners[side_idx]
                end = corners[(side_idx + 1) % SQUARE_CORNERS]
                for t in range(frames_per_side):
                    alpha = 0.5 * (1.0 - np.cos(np.pi * t / frames_per_side))
                    poses[frame] = start + (end - start) * alpha
                    frame += 1
        return poses

    left_eef_all = make_square_poses(init_left, corner_offsets)
    right_eef_all = make_square_poses(init_right, corner_offsets)

    # Joint positions: hold default for all frames (legs/waist unchanged)
    joint_pos_all = np.tile(DEFAULT_DOF_POS, (total_frames, 1))
    dt = 1.0 / 50.0
    joint_vel_all = np.zeros_like(joint_pos_all)
    joint_vel_all[1:] = (joint_pos_all[1:] - joint_pos_all[:-1]) / dt

    # Pelvis at (0, 0, 0.8), identity orientation
    body_pos_w = np.zeros((total_frames, 1, 3))
    body_pos_w[:, 0, :] = pelvis_pos
    body_quat_w = np.zeros((total_frames, 1, 4))
    body_quat_w[:, 0, 0] = 1.0  # wxyz: w=1

    return {
        "joint_pos": joint_pos_all,
        "joint_vel": joint_vel_all,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "left_eef_pose": left_eef_all,
        "right_eef_pose": right_eef_all,
    }


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Relative RPY weights for the "conductor" orientation sweep.
# Roll leads (the palm banks into the lateral sweep), yaw follows the
# tangent heading, pitch tracks the vertical velocity.
ROT_SWEEP_RATIO = np.array([1.0, 0.6, 0.8])  # roll, pitch, yaw


def generate_infinity_motion(
    width: float = 0.24,
    height: float = 0.12,
    frames_per_loop: int = 300,
    num_loops: int = 2,
    lateral_offset: float = 0.25,
    rot_amp_deg: float = 25.0,
    vertical_offset: float = 0.13,
    nominal_height: float = NOMINAL_HEIGHT,
):
    """Generate a figure-eight (Gerono lemniscate) EEF motion in the world frame.

    Both hands trace an infinity/figure-eight symbol in the YZ plane
    (lateral/up) centered on their initial positions.  The Gerono
    parameterization is used because it is smooth (C-inf), periodic, and
    self-intersecting at the center:

        dy(theta) = (width / 2) * sin(theta)            # lateral, extent = width
        dz(theta) = height * sin(theta) * cos(theta)    # vertical, extent = height

    theta sweeps 0 -> 2*pi over each loop.  Since sin(0) = 0 the curve
    starts at the center (initial pose); a raised-cosine amplitude envelope
    over the first/last half-loop ramps the motion in and out so both the
    position AND velocity are continuous with the held safety prefix.

    Poses are emitted in the **ground_heading** frame: z = 0 is the ground,
    so the EEF centers sit at
    ``[0.15, +/-lateral_offset, vertical_offset + 0.73]``, where 0.73 is the
    nominal pelvis height the policy adds when
    ``reference_frame == "ground_heading"``
    (see ``_get_current_reference_eef_poses``).

    ``lateral_offset`` sets the hold-pose |y| of each hand (default 0.25 m)
    and ``vertical_offset`` its height above the nominal pelvis height
    (default 0.13 m -> z = 0.86 m).  The policy's own hold pose during the
    safety prefix is ``[0.15, +/-0.20, 0.05 + 0.73]``, so offsets other than
    (0.20, 0.05) introduce a step at the prefix handoff.

    Do NOT run ``convert_to_ground_heading.py`` on the output -- that script
    is for pelvis-frame sources and would add a second +0.73 m offset.

    Returns dict matching the inference .npz format (ground_heading EEF poses).
    """
    SAFETY_FRAMES = 250
    motion_frames = frames_per_loop * num_loops
    total_frames = SAFETY_FRAMES + motion_frames

    # Pelvis anchor. In the ground_heading frame this sits on the ground
    # (z = nominal_height); in the pelvis frame nominal_height = 0 so the
    # anchor is at the origin and EEF z is measured relative to the pelvis.
    pelvis_pos = np.array([0.0, 0.0, nominal_height])

    # Initial EEF poses (identity rotation).
    # x matches DEFAULT_*_EEF; y is set by lateral_offset and z by
    # vertical_offset, both measured above nominal_height.
    init_left = np.eye(4)
    init_left[:3, 3] = np.array([0.15, lateral_offset, vertical_offset + nominal_height])
    init_right = np.eye(4)
    init_right[:3, 3] = np.array([0.15, -lateral_offset, vertical_offset + nominal_height])

    # Raised-cosine amplitude envelope: ramp up over the first half-loop,
    # hold at 1.0, ramp down over the last half-loop.
    ramp = max(1, frames_per_loop // 2)
    env = np.ones(motion_frames)
    ramp = min(ramp, motion_frames // 2)
    if ramp > 0:
        up = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        env[:ramp] = up
        env[motion_frames - ramp:] = up[::-1]

    def make_infinity_poses(init_pose, phase: float = 0.0):
        """Build [total_frames, 4, 4] trajectory for one hand.

        ``phase`` (radians) offsets theta.  sin(phase) = 0 for phase in
        {0, pi}, so the curve still starts at the center pose.

        Orientation is driven by the same theta as position ("conductor"
        sweep), so the hand banks into the figure instead of holding a fixed
        rotation:
            roll  ~ -sin(theta)    banks against the lateral sweep
            pitch ~ -cos(2*theta)  follows vertical velocity (d/dtheta of dz)
            yaw   ~  cos(theta)    follows the tangent heading

        Each channel is scaled by ``rot_amp_deg * ROT_SWEEP_RATIO`` and gated
        by the same raised-cosine envelope as position, so the rotation ramps
        in from and back to identity.

        A ``phase`` of pi produces an exact sagittal mirror of the phase-0
        hand, so no extra sign flipping is needed.  Under the mirror
        M = diag(1, -1, 1) a pose maps as p -> M p and R -> M R M, which in
        RPY terms negates roll and yaw while leaving pitch unchanged.  The pi
        shift does precisely that: sin and cos are odd under it (negating
        roll and yaw, and dy), while cos(2*theta) is even (leaving pitch and
        dz alone).
        """
        amp = np.radians(rot_amp_deg) * ROT_SWEEP_RATIO

        poses = np.zeros((total_frames, 4, 4))
        # Safety prefix: hold initial pose
        for i in range(SAFETY_FRAMES):
            poses[i] = init_pose.copy()

        for m in range(motion_frames):
            theta = 2.0 * np.pi * (m % frames_per_loop) / frames_per_loop + phase
            a = env[m]

            dy = a * (width / 2.0) * np.sin(theta)
            dz = a * height * np.sin(theta) * np.cos(theta)

            roll = a * amp[0] * -np.sin(theta + np.pi)
            pitch = a * amp[1] * -np.cos(2.0 * (theta))
            yaw = a * amp[2] * np.cos(theta + np.pi)

            T = init_pose.copy()
            T[1, 3] += dy   # Y (lateral)
            T[2, 3] += dz   # Z (up)
            # Rotate about the hand's own axes, applied to the base rotation.
            T[:3, :3] = init_pose[:3, :3] @ _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
            poses[SAFETY_FRAMES + m] = T
        return poses

    # Right hand runs pi out of phase, which is an exact sagittal mirror of
    # the left: the hands sweep symmetrically about the body midline rather
    # than converging on it together.
    left_eef_all = make_infinity_poses(init_left, phase=0.0)
    right_eef_all = make_infinity_poses(init_right, phase=np.pi)

    # Joint positions: hold default for all frames (legs/waist unchanged)
    joint_pos_all = np.tile(DEFAULT_DOF_POS, (total_frames, 1))
    dt = 1.0 / 50.0
    joint_vel_all = np.zeros_like(joint_pos_all)
    joint_vel_all[1:] = (joint_pos_all[1:] - joint_pos_all[:-1]) / dt

    # Pelvis anchor at (0, 0, nominal_height), identity orientation
    body_pos_w = np.zeros((total_frames, 1, 3))
    body_pos_w[:, 0, :] = pelvis_pos
    body_quat_w = np.zeros((total_frames, 1, 4))
    body_quat_w[:, 0, 0] = 1.0  # wxyz: w=1

    return {
        "joint_pos": joint_pos_all,
        "joint_vel": joint_vel_all,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "left_eef_pose": left_eef_all,
        "right_eef_pose": right_eef_all,
    }


# ---------------------------------------------------------------------------
# 4/4 conducting pattern (right hand)
# ---------------------------------------------------------------------------
# Normalized (dy, dz) control points for one 4/4 measure, in the frontal YZ
# plane.  dy > 0 is toward the robot's left (inward for the right hand),
# dz > 0 is up.  Points are stored in "conductor's view" (dy > 0 = outward for
# the right hand) and dy is negated when built, so beat 2 lands inward.
P_TOP = np.array([0.00, 1.80])    # apex of the upbeat rebound
P1 = np.array([0.00, 0.00])       # beat 1 - the downbeat, bottom center
P2 = np.array([-1.15, -0.03])     # beat 2 - inward
P3 = np.array([1.00, -0.01])      # beat 3 - outward
P4 = np.array([1.10, 0.26])       # beat 4 - outward and rising
P_HOOK = np.array([1.33, 0.16])   # outer hook between beat 3 and beat 4

# Radius of the circular wrap that turns the pattern around at beat 2.
CONDUCT_WRAP_RADIUS = 0.10

# Relative RPY weights for the conducting wrist. Roll dominates (the hand
# banks across the pattern), pitch tips with height, yaw turns slightly.
CONDUCT_ROT_RATIO = np.array([1.0, 0.5, 0.35])  # roll, pitch, yaw


def cubic_bezier(p0, c1, c2, p1, u):
    """Evaluate a cubic Bezier at parameter(s) ``u`` in [0, 1]."""
    u = np.asarray(u, dtype=float)[..., None]
    return (
        (1.0 - u) ** 3 * p0
        + 3.0 * (1.0 - u) ** 2 * u * c1
        + 3.0 * (1.0 - u) * u**2 * c2
        + u**3 * p1
    )


def conducting_44_circular_wrap(tau, wrap_radius: float = CONDUCT_WRAP_RADIUS):
    """Sample the closed 4/4 conducting loop at phase(s) ``tau`` in [0, 1).

    Seven explicit segments with hand-placed Bezier handles, plus a circular
    arc that wraps the hand around beat 2 instead of cusping there:

    ==============  ==========================  =========================
    phase           segment                     shape
    ==============  ==========================  =========================
    0.00 - 0.18     beat 1 -> beat 2            cubic Bezier
    0.18 - 0.34     wrap around beat 2          half-circle, radius r
    0.34 - 0.56     wrap exit -> beat 3         cubic Bezier
    0.56 - 0.64     beat 3 -> outer hook        cubic Bezier
    0.64 - 0.72     hook -> beat 4              cubic Bezier
    0.72 - 0.88     beat 4 -> apex              cubic Bezier
    0.88 - 1.00     apex -> beat 1              cubic Bezier
    ==============  ==========================  =========================

    The wrap is centered ``wrap_radius`` above ``P2`` and swept from
    -pi/2 through -3pi/2, so it enters at ``P2`` and exits at
    ``P2 + [0, 2 * wrap_radius]``.

    Positions are continuous across every join.  Handles are placed by hand
    rather than derived from shared tangents, so tangent direction and speed
    are *not* matched at the joins -- expect velocity steps there.
    """
    tau = np.mod(np.asarray(tau, dtype=float), 1.0)
    flat = tau.ravel()
    xy = np.zeros((flat.size, 2), dtype=float)

    center_2 = P2 + np.array([0.0, wrap_radius])
    q_after_2 = P2 + np.array([0.0, 2.0 * wrap_radius])

    for i, t in enumerate(flat):
        if 0.00 <= t < 0.18:
            u = t / 0.18
            xy[i] = cubic_bezier(
                P1,
                np.array([-0.24, 0.28]),
                P2 + np.array([0.42, 0.00]),
                P2,
                np.array([u]),
            )[0]
        elif 0.18 <= t < 0.34:
            s = (t - 0.18) / (0.34 - 0.18)
            theta = -0.5 * np.pi - np.pi * s
            xy[i] = center_2 + wrap_radius * np.array([np.cos(theta), np.sin(theta)])
        elif 0.34 <= t < 0.56:
            u = (t - 0.34) / (0.56 - 0.34)
            xy[i] = cubic_bezier(
                q_after_2,
                q_after_2 + np.array([0.48, 0.00]),
                np.array([0.28, 0.44]),
                P3,
                np.array([u]),
            )[0]
        elif 0.56 <= t < 0.64:
            u = (t - 0.56) / (0.64 - 0.56)
            xy[i] = cubic_bezier(
                P3,
                np.array([1.18, 0.00]),
                np.array([1.30, 0.06]),
                P_HOOK,
                np.array([u]),
            )[0]
        elif 0.64 <= t < 0.72:
            u = (t - 0.64) / (0.72 - 0.64)
            xy[i] = cubic_bezier(
                P_HOOK,
                np.array([1.28, 0.25]),
                np.array([1.18, 0.25]),
                P4,
                np.array([u]),
            )[0]
        elif 0.72 <= t < 0.88:
            u = (t - 0.72) / (0.88 - 0.72)
            xy[i] = cubic_bezier(
                P4,
                np.array([0.95, 0.22]),
                np.array([0.34, 0.82]),
                P_TOP,
                np.array([u]),
            )[0]
        else:
            u = (t - 0.88) / (1.00 - 0.88)
            xy[i] = cubic_bezier(
                P_TOP,
                np.array([0.00, 1.20]),
                np.array([0.00, 0.35]),
                P1,
                np.array([u]),
            )[0]

    return xy.reshape(tau.shape + (2,))


def generate_conduct_motion(
    beat_width: float = 0.30,
    beat_height: float = 0.40,
    frames_per_beat: int = 60,
    num_measures: int = 4,
    center_x: float = 0.22,
    center_y: float = 0.22,
    vertical_offset: float = 0.17,
    rot_amp_deg: float = 0.0,
    nominal_height: float = NOMINAL_HEIGHT,
):
    """Generate a 4/4 conducting pattern with the right arm; left arm held.

    The left EEF is pinned to the policy's own default hold pose
    (``DEFAULT_LEFT_EEF + NOMINAL_HEIGHT`` = ``[0.15, 0.20, 0.78]``, identity
    rotation) for every frame, so it contributes no reference motion and the
    prefix handoff is stepless on that side.

    The right EEF traces the standard right-hand 4/4 conducting pattern in
    the frontal (YZ) plane at constant x: down on 1, inward on 2, outward on
    3, up on 4, with a rebound between beats.

    The shape comes from :func:`conducting_44_circular_wrap` -- seven
    explicitly authored cubic-Bezier segments through ``P1``..``P4``,
    ``P_HOOK`` and ``P_TOP``, with a half-circle wrap of radius
    ``CONDUCT_WRAP_RADIUS`` rounding the turnaround at beat 2.

    ``beat_width`` and ``beat_height`` are the *full* Y and Z spans of the
    traced pattern in meters (the normalized pattern is rescaled to unit span
    per axis first, so the achieved extents match the requested spans despite
    the curve overshooting its control points).

    ``center_y`` is given as a positive magnitude and applied as -center_y
    (the right hand sits on the robot's right).  Poses are emitted in the
    **ground_heading** frame (z = 0 at the ground).

    ``rot_amp_deg`` defaults to 0, so orientation is held at identity and the
    pattern is a pure position test.  Set it above 0 to have the wrist bank
    across the beat, driven by the pattern position and gated by the same
    envelope as position so it starts and ends at identity.
    """
    SAFETY_FRAMES = 250
    BEATS_PER_MEASURE = 4
    frames_per_measure = BEATS_PER_MEASURE * frames_per_beat
    motion_frames = frames_per_measure * num_measures
    total_frames = SAFETY_FRAMES + motion_frames

    # One measure of normalized offsets, tiled across all measures.
    phase = np.arange(frames_per_measure) / frames_per_measure
    one_measure = conducting_44_circular_wrap(phase)

    # Anchors are stored in conductor's view; negate dy so that for the right
    # hand beat 2 swings inward (+Y, toward the robot's left) and beat 3 out.
    one_measure = one_measure * np.array([-1.0, 1.0])

    # Rescale so the *sampled* pattern spans exactly [-0.5, +0.5] per axis.
    # The anchors are asymmetric and the curve overshoots them, so normalizing
    # against the achieved extremes is what makes beat_width / beat_height
    # true spans rather than nominal amplitudes.
    lo = one_measure.min(axis=0)
    hi = one_measure.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    one_measure = (one_measure - (lo + hi) / 2.0) / span

    norm = np.tile(one_measure, (num_measures, 1))  # [motion_frames, 2]

    # Ramp the pattern in and out over a single beat so the hand leaves and
    # returns to its center pose with continuous velocity.
    ramp = min(frames_per_beat, motion_frames // 2)
    env = np.ones(motion_frames)
    if ramp > 0:
        up = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        env[:ramp] = up
        env[motion_frames - ramp:] = up[::-1]

    # Pattern is normalized to unit span per axis, so these are full spans.
    u = beat_width
    v = beat_height
    amp = np.radians(rot_amp_deg) * CONDUCT_ROT_RATIO

    # Left hand: the policy's default hold pose, every frame.
    left_hold = DEFAULT_LEFT_EEF.copy()
    left_hold[2, 3] += nominal_height
    left_eef_all = np.tile(left_hold, (total_frames, 1, 1))

    # Right hand: center pose + conducting pattern.
    right_center = np.eye(4)
    right_center[:3, 3] = np.array([
        center_x, -center_y, vertical_offset + nominal_height
    ])

    right_eef_all = np.zeros((total_frames, 4, 4))
    for i in range(SAFETY_FRAMES):
        right_eef_all[i] = right_center.copy()

    for m in range(motion_frames):
        a = env[m]
        dy_n, dz_n = norm[m]

        T = right_center.copy()
        T[1, 3] += a * u * dy_n
        T[2, 3] += a * v * dz_n

        # Wrist follows the pattern: bank against the lateral sweep, tip with
        # height, turn slightly with the lateral direction.
        roll = a * amp[0] * -dy_n
        pitch = a * amp[1] * -dz_n
        yaw = a * amp[2] * -dy_n
        T[:3, :3] = right_center[:3, :3] @ _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
        right_eef_all[SAFETY_FRAMES + m] = T

    # Joint positions: hold default for all frames.
    joint_pos_all = np.tile(DEFAULT_DOF_POS, (total_frames, 1))
    dt = 1.0 / 50.0
    joint_vel_all = np.zeros_like(joint_pos_all)
    joint_vel_all[1:] = (joint_pos_all[1:] - joint_pos_all[:-1]) / dt

    # Pelvis anchor at (0, 0, nominal_height), identity orientation.
    body_pos_w = np.zeros((total_frames, 1, 3))
    body_pos_w[:, 0, 2] = nominal_height
    body_quat_w = np.zeros((total_frames, 1, 4))
    body_quat_w[:, 0, 0] = 1.0  # wxyz: w=1

    return {
        "joint_pos": joint_pos_all,
        "joint_vel": joint_vel_all,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "left_eef_pose": left_eef_all,
        "right_eef_pose": right_eef_all,
    }


def generate_hold_motion():
    """Hold the default pose for 250 safety frames + 1000 motion frames = 1250 total.

    EEF poses are in the **pelvis frame** and match the hardcoded default
    placeholders used by ``generate_motion``'s safety prefix
    (``[0.15, ±0.20, 0.05]`` with identity rotation). No FK is run.
    """
    SAFETY_FRAMES = 250
    MOTION_FRAMES = 1000
    total_frames = SAFETY_FRAMES + MOTION_FRAMES

    default_left = np.eye(4)
    default_left[:3, 3] = np.array([0.15, 0.20, 0.05])
    default_right = np.eye(4)
    default_right[:3, 3] = np.array([0.15, -0.20, 0.05])

    left_eef_all = np.tile(default_left, (total_frames, 1, 1))
    right_eef_all = np.tile(default_right, (total_frames, 1, 1))

    joint_pos_all = np.tile(DEFAULT_DOF_POS, (total_frames, 1))
    joint_vel_all = np.zeros_like(joint_pos_all)

    # Pelvis at origin, identity orientation (same convention as generate_motion)
    body_pos_w = np.zeros((total_frames, 1, 3))
    body_quat_w = np.zeros((total_frames, 1, 4))
    body_quat_w[:, 0, 0] = 1.0  # wxyz: w=1

    return {
        "joint_pos": joint_pos_all,
        "joint_vel": joint_vel_all,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "left_eef_pose": left_eef_all,
        "right_eef_pose": right_eef_all,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate arm-tracking reference motion")
    parser.add_argument("--mode", type=str, default="random",
                        choices=["random", "square", "infinity", "conduct", "hold"],
                        help="Motion type: 'random' (joint sampling), 'square' (YZ plane, world frame), "
                             "'infinity' (figure-eight / Gerono lemniscate, YZ plane, ground_heading), "
                             "'conduct' (4/4 conducting with the right arm, left arm held, "
                             "ground_heading), "
                             "or 'hold' (default pose for 1000 frames after 250-frame safety prefix)")
    parser.add_argument("--num-waypoints", type=int, default=10, help="Number of random waypoints (random mode)")
    parser.add_argument("--frames-per-wp", type=int, default=100, help="Interpolation frames between waypoints")
    parser.add_argument("--side-length", type=float, default=0.10, help="Square side length in meters (square mode)")
    parser.add_argument("--no-smooth", action="store_true",
                        help="Disable interpolation between waypoints (random mode). "
                             "Each waypoint is held for --frames-per-wp frames.")
    parser.add_argument("--max-step", type=float, default=None,
                        help="Max joint displacement (rad) between consecutive waypoints. "
                             "Produces a bounded random walk instead of independent samples. "
                             "Suggested range: 0.15 (smooth) to 0.5 (diverse).")
    parser.add_argument("--num-loops", type=int, default=1, help="Number of loops (square / infinity modes)")
    parser.add_argument("--width", type=float, default=0.24,
                        help="Figure-eight full lateral (Y) span in meters (infinity mode); "
                             "the sweep is +/- width/2")
    parser.add_argument("--height", type=float, default=0.12,
                        help="Figure-eight vertical (Z) extent in meters (infinity mode)")
    parser.add_argument("--lateral-offset", type=float, default=0.25,
                        help="Hold-pose |y| of each hand in meters (infinity mode). "
                             "The policy's built-in hold pose uses 0.20.")
    parser.add_argument("--vertical-offset", type=float, default=0.13,
                        help="Hold-pose height above the nominal pelvis height (0.73 m) "
                             "in meters (infinity mode). Default 0.13 -> z = 0.86 m. "
                             "The policy's built-in hold pose uses 0.05 -> z = 0.78 m.")
    parser.add_argument("--rot-amp-deg", type=float, default=None,
                        help="Peak orientation sweep amplitude in degrees (infinity/conduct modes). "
                             "Roll/pitch/yaw are scaled by (1.0, 0.6, 0.8) of this for infinity "
                             "and (1.0, 0.5, 0.35) for conduct. Set 0 for position-only. "
                             "Defaults: 25 for infinity, 0 (rotation disabled) for conduct.")
    parser.add_argument("--beat-width", type=float, default=0.30,
                        help="Full lateral (Y) span of the conducting pattern in meters "
                             "(conduct mode)")
    parser.add_argument("--beat-height", type=float, default=0.40,
                        help="Full vertical (Z) span of the conducting pattern in meters "
                             "(conduct mode)")
    parser.add_argument("--frames-per-beat", type=int, default=60,
                        help="Frames per beat (conduct mode). Must be even. "
                             "60 = 1.2 s/beat = 50 bpm at 50 Hz.")
    parser.add_argument("--num-measures", type=int, default=4,
                        help="Number of 4/4 measures (conduct mode)")
    parser.add_argument("--center-x", type=float, default=0.22,
                        help="Forward (X) offset of the conducting center in meters (conduct mode)")
    parser.add_argument("--center-y", type=float, default=0.22,
                        help="Lateral |Y| offset of the conducting center in meters (conduct mode); "
                             "applied to the robot's right")
    parser.add_argument("--frames-per-loop", type=int, default=300,
                        help="Frames per figure-eight loop (infinity mode; 300 = 6 s at 50 Hz)")
    parser.add_argument("--frame", type=str, default="ground_heading",
                        choices=["ground_heading", "pelvis"],
                        help="Reference frame for infinity/conduct EEF poses. "
                             "'ground_heading' adds the nominal pelvis height (0.73 m) to z; "
                             "'pelvis' emits z relative to the pelvis (no offset).")
    parser.add_argument("--seed", type=int, default=30, help="Random seed (random mode)")
    parser.add_argument("--output", type=str, default="arm_tracking_ref.npz", help="Output .npz path")
    args = parser.parse_args()

    # ground_heading adds the nominal pelvis height to z; pelvis frame uses 0.
    nominal_height = NOMINAL_HEIGHT if args.frame == "ground_heading" else 0.0

    if args.mode == "hold":
        total = 250 + 1000
        print(f"[hold] 250 safety frames + 1000 frames default pose = {total} total frames (25 s at 50 Hz)")
        motion = generate_hold_motion()
    elif args.mode == "square":
        frames_per_side = args.frames_per_wp
        total = 250 + 4 * args.num_loops * frames_per_side
        print(f"[square] 250 safety frames + {args.num_loops} loop(s) × 4 sides × {frames_per_side} frames = {total} total frames")
        motion = generate_square_motion(
            side_length=args.side_length,
            frames_per_side=frames_per_side,
            num_loops=args.num_loops,
        )
    elif args.mode == "infinity":
        total = 250 + args.frames_per_loop * args.num_loops
        print(f"[infinity] 250 safety frames + {args.num_loops} loop(s) × {args.frames_per_loop} frames = {total} total frames")
        print(f"[infinity] ground_heading frame; hold pose "
              f"[0.15, +/-{args.lateral_offset:.3f}, "
              f"{args.vertical_offset + NOMINAL_HEIGHT:.3f}]")
        print(f"[infinity] Y sweep +/-{args.width / 2:.3f} m, "
              f"Z extent +/-{args.height / 2:.3f} m, right hand pi out of phase")
        rot_amp = 25.0 if args.rot_amp_deg is None else args.rot_amp_deg
        _rot = np.radians(rot_amp) * ROT_SWEEP_RATIO
        print(f"[infinity] conductor rotation sweep: roll +/-{np.degrees(_rot[0]):.1f} deg, "
              f"pitch +/-{np.degrees(_rot[1]):.1f} deg, yaw +/-{np.degrees(_rot[2]):.1f} deg")
        print(f"[infinity] frame: {args.frame}")
        motion = generate_infinity_motion(
            width=args.width,
            height=args.height,
            frames_per_loop=args.frames_per_loop,
            num_loops=args.num_loops,
            lateral_offset=args.lateral_offset,
            rot_amp_deg=rot_amp,
            vertical_offset=args.vertical_offset,
            nominal_height=nominal_height,
        )
    elif args.mode == "conduct":
        total = 250 + 4 * args.frames_per_beat * args.num_measures
        bpm = 60.0 * 50.0 / args.frames_per_beat
        print(f"[conduct] 250 safety frames + {args.num_measures} measure(s) x 4 beats x "
              f"{args.frames_per_beat} frames = {total} total frames")
        print(f"[conduct] tempo {bpm:.0f} bpm; right arm conducts 4/4, left arm held at "
              f"[0.15, 0.200, {0.05 + NOMINAL_HEIGHT:.3f}]")
        print(f"[conduct] pattern center [{args.center_x:.3f}, -{args.center_y:.3f}, "
              f"{args.vertical_offset + NOMINAL_HEIGHT:.3f}], "
              f"span {args.beat_width:.3f} m wide x {args.beat_height:.3f} m tall")
        rot_amp = 0.0 if args.rot_amp_deg is None else args.rot_amp_deg
        if rot_amp == 0.0:
            print("[conduct] rotation disabled (identity orientation throughout)")
        else:
            _rot = np.radians(rot_amp) * CONDUCT_ROT_RATIO
            print(f"[conduct] wrist rotation: roll +/-{np.degrees(_rot[0]):.1f} deg, "
                  f"pitch +/-{np.degrees(_rot[1]):.1f} deg, yaw +/-{np.degrees(_rot[2]):.1f} deg")
        print(f"[conduct] frame: {args.frame}")
        motion = generate_conduct_motion(
            beat_width=args.beat_width,
            beat_height=args.beat_height,
            frames_per_beat=args.frames_per_beat,
            num_measures=args.num_measures,
            center_x=args.center_x,
            center_y=args.center_y,
            vertical_offset=args.vertical_offset,
            rot_amp_deg=rot_amp,
            nominal_height=nominal_height,
        )
    else:
        total = 250 + args.num_waypoints * args.frames_per_wp
        print(f"[random] 250 safety frames + {args.num_waypoints} waypoints × {args.frames_per_wp} frames = {total} total frames")
        smooth = not args.no_smooth
        label = "smooth" if smooth else "step"
        print(f"[random] interpolation: {label}")
        motion = generate_motion(
            num_waypoints=args.num_waypoints,
            frames_per_wp=args.frames_per_wp,
            seed=args.seed,
            smooth=smooth,
            max_step=args.max_step,
        )

    out_path = Path(args.output)
    np.savez(out_path, **motion)
    print(f"Saved to {out_path}")
    print(f"Keys: {list(motion.keys())}")
    for k, v in motion.items():
        print(f"  {k}: {v.shape}")


if __name__ == "__main__":
    main()
