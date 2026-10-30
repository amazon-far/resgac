#!/usr/bin/env python3
"""VLA trajectory generator extension for mime/wall-touch poses.

Extends the standard VLA trajectory generator to include orientations that
lie at the Euler XYZ gimbal lock singularity (pitch=±90°), which cannot be
reliably sampled via uniform Euler angle sampling.

Instead, this module samples waypoint orientations directly as rotation matrices
using axis-angle perturbations around target "mime poses" (palm-forward, etc.),
then interpolates via Lie algebra (same as the base generator).

Key mime poses (left arm, pelvis frame):
  - "wall_touch": palm forward (+X), thumb right (-Y)
    EE frame: Z_local=thumb, -Y_local=palm normal
    R_left = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]

Target use case: demonstration trajectories for mime-like gestures where
the robot pushes palms forward against an imaginary wall.

Usage:
    python tools/generate_vla_trajectories_extension.py \
        --num-trajectories 2000 \
        --output data/trajectories/vla_mime_2k.pt \
        --total-steps 1000 \
        --sampling-interval 200-500 \
        --pose-type wall_touch \
        --orientation-noise-deg 30
"""

import argparse
import math
import os
import random
import time
from typing import Optional

import sys

import torch
import numpy as np

# Ensure tools package is importable when run directly
if __name__ == "__main__":
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.dirname(_script_dir)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

# Import shared utilities from base VLA generator
from tools.generate_vla_trajectories import (
    rotmat_to_rot6d,
    rot6d_to_rotmat,
    rotmat_log,
    rotmat_exp,
    cosine_alpha,
    mixed_interpolation,
    interpolate_position,
    interpolate_rotation,
    sample_position,
    LEFT_POS_MIN,
    LEFT_POS_MAX,
    RIGHT_POS_MIN,
    RIGHT_POS_MAX,
)


# ============================================================================
# Mime pose definitions (rotation matrices in pelvis frame)
# ============================================================================
# EE frame convention (left_wrist_yaw_link):
#   local +Z = thumb direction
#   local -Y = palm normal (outward from palm)
#   local +X = fingers/forearm direction (right-hand rule completion)

# Left arm: palm forward (+X_pelvis), thumb right (-Y_pelvis)
#   -Y_local → +X_pelvis  =>  Y_local = [-1, 0, 0]
#   +Z_local → -Y_pelvis  =>  Z_local = [0, -1, 0]
#   +X_local = Y × Z = [-1,0,0] × [0,-1,0] = [0, 0, 1] (up)
MIME_WALL_TOUCH_LEFT = torch.tensor([
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0],
    [1.0,  0.0,  0.0],
], dtype=torch.float32)

# Right arm: palm forward (+X_pelvis), physically upright, thumb left.
# The mirrored right-hand mesh has +Y_local as its outward palm normal.
#   +Y_local → +X_pelvis  =>  Y_local = [1, 0, 0]
#   +X_local → +Z_pelvis  =>  X_local = [0, 0, 1] (up)
#   +Z_local → +Y_pelvis  =>  Z_local = [0, 1, 0] (thumb left)
MIME_WALL_TOUCH_RIGHT = torch.tensor([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
], dtype=torch.float32)

# Additional mime poses can be added here:
# e.g., "hands_up" (palms forward, thumbs up), "T-pose", etc.

# Left arm: palm forward, thumb UP (+Z_pelvis)
#   -Y_local → +X_pelvis  =>  Y_local = [-1, 0, 0]
#   +Z_local → +Z_pelvis  =>  Z_local = [0, 0, 1]
#   +X_local = Y × Z = [-1,0,0] × [0,0,1] = [0, 1, 0] (left)
MIME_STOP_LEFT = torch.tensor([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=torch.float32)

# Right arm: palm forward, thumb UP (+Z_pelvis).
# Correct sagittal reflection of the left "stop" pose: R_right = M R_left M
# with M = diag(1, -1, 1). (The previous value was a verbatim copy of the left
# matrix, which is NOT a valid mirror — it commanded the right wrist to the
# left arm's orientation.)
MIME_STOP_RIGHT = torch.tensor([
    [0.0,  1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=torch.float32)


POSE_REGISTRY = {
    "wall_touch": (MIME_WALL_TOUCH_LEFT, MIME_WALL_TOUCH_RIGHT),
    "stop": (MIME_STOP_LEFT, MIME_STOP_RIGHT),
}


# ============================================================================
# Rotation sampling around target poses (singularity-free)
# ============================================================================

def sample_rotation_around_target(
    n: int,
    R_target: torch.Tensor,
    noise_deg: float = 30.0,
) -> torch.Tensor:
    """Sample n rotations near a target rotation matrix using axis-angle noise.

    Avoids Euler angle parameterization entirely. Samples a random axis and
    a random angle uniformly in [0, noise_deg], then applies as perturbation:
        R_sampled = R_target @ exp(noise)

    This gives uniform coverage on the SO(3) geodesic ball around R_target.

    Args:
        n: Number of samples.
        R_target: [3, 3] target rotation matrix (center of distribution).
        noise_deg: Maximum angular deviation from target in degrees.

    Returns:
        R_samples: [n, 3, 3] rotation matrices.
    """
    noise_rad = noise_deg * (math.pi / 180.0)

    # Sample random axes uniformly on the unit sphere
    axes = torch.randn(n, 3)
    axes = axes / torch.norm(axes, dim=-1, keepdim=True).clamp(min=1e-8)

    # Sample angles uniformly in [0, noise_rad]
    # Use cubic root for uniform area on sphere: angle ~ u^(1/3) * max_angle
    # Actually for SO(3), uniform in angle gives more weight to larger angles
    # which is fine for coverage. For truly uniform on the ball:
    # angle = noise_rad * (torch.rand(n) ** (1.0/3.0))  # uniform volume on 3-ball
    angles = noise_rad * (torch.rand(n) ** (1.0 / 3.0))

    # Axis-angle vectors
    omega = axes * angles.unsqueeze(-1)  # [n, 3]

    # Perturbation rotation matrices
    R_perturb = rotmat_exp(omega)  # [n, 3, 3]

    # Apply perturbation in body frame: R_sampled = R_target @ R_perturb
    R_target_exp = R_target.unsqueeze(0).expand(n, -1, -1)
    R_samples = R_target_exp @ R_perturb

    return R_samples


def sample_rotation_mixed(
    n: int,
    R_target: torch.Tensor,
    noise_deg: float = 30.0,
    target_ratio: float = 0.7,
    euler_min_deg: Optional[torch.Tensor] = None,
    euler_max_deg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample rotations: mix of target-centered and (optionally) uniform Euler.

    Args:
        n: Total number of samples.
        R_target: [3, 3] center pose.
        noise_deg: Angular deviation for target-centered samples.
        target_ratio: Fraction of samples from target distribution.
        euler_min_deg: If provided, remaining samples use Euler uniform.
        euler_max_deg: If provided, remaining samples use Euler uniform.

    Returns:
        R_samples: [n, 3, 3]
    """
    n_target = round(n * target_ratio)
    n_euler = n - n_target

    R_target_samples = sample_rotation_around_target(n_target, R_target, noise_deg)

    if n_euler > 0 and euler_min_deg is not None and euler_max_deg is not None:
        from tools.generate_vla_trajectories import sample_rotation as euler_sample_rotation
        R_euler_samples = euler_sample_rotation(n_euler, euler_min_deg, euler_max_deg)
        return torch.cat([R_target_samples, R_euler_samples], dim=0)

    return R_target_samples


# ============================================================================
# Extended position bounds for mime poses (arm extended forward)
# ============================================================================

# For wall-touch, the arm reaches further forward than typical VLA manipulation.
# X-reach capped at 0.38 m (was 0.45): combined with the palm-forward wall-touch
# orientation, reaching to 0.45 m put ~20% of targets beyond arm range (verified
# via offline IK). 0.38 m keeps the extended-reach character while dropping the
# unreachable rate to ~4-5% (comparable to the trainable phaseDE trajectory).
MIME_LEFT_POS_MIN = torch.tensor([0.15, -0.05, 0.10])
MIME_LEFT_POS_MAX = torch.tensor([0.38,  0.25, 0.50])

MIME_RIGHT_POS_MIN = torch.tensor([0.15, -0.25, 0.10])
MIME_RIGHT_POS_MAX = torch.tensor([0.38,  0.05, 0.50])


# ============================================================================
# Trajectory generation (rotation-matrix-native, no Euler sampling)
# ============================================================================

def generate_mime_arm_trajectory(
    num_waypoints: int,
    total_steps: int,
    pos_min: torch.Tensor,
    pos_max: torch.Tensor,
    R_target: torch.Tensor,
    noise_deg: float = 30.0,
    smooth: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a trajectory for one arm around a mime target pose.

    Args:
        num_waypoints: Number of waypoints.
        total_steps: Total trajectory steps.
        pos_min, pos_max: Position bounds [3].
        R_target: [3, 3] target rotation (mime pose center).
        noise_deg: Orientation noise around target.
        smooth: If True, interpolate. If False, piecewise-constant.

    Returns:
        pos_traj: [total_steps, 3]
        rot6d_traj: [total_steps, 6]
    """
    # Sample waypoints
    all_pos = sample_position(num_waypoints + 1, pos_min, pos_max)
    all_rotmat = sample_rotation_around_target(num_waypoints + 1, R_target, noise_deg)

    # Random segment durations
    num_segments = num_waypoints
    raw_durations = torch.rand(num_segments) + 0.5
    durations = (raw_durations / raw_durations.sum() * total_steps).long()
    durations[-1] += total_steps - durations.sum()

    pos_traj = torch.zeros(total_steps, 3)
    rotmat_traj = torch.zeros(total_steps, 3, 3)

    t = 0
    for seg in range(num_segments):
        seg_len = durations[seg].item()
        if seg_len <= 0:
            continue

        p0, p1 = all_pos[seg], all_pos[seg + 1]
        R0, R1 = all_rotmat[seg], all_rotmat[seg + 1]

        if smooth:
            use_cosine = random.random() < 0.5
            alpha_linear = torch.linspace(0.0, 1.0, seg_len)
            alpha = mixed_interpolation(alpha_linear, use_cosine)

            pos_traj[t:t + seg_len] = interpolate_position(
                p0.unsqueeze(0).expand(seg_len, -1),
                p1.unsqueeze(0).expand(seg_len, -1),
                alpha,
            )
            rotmat_traj[t:t + seg_len] = interpolate_rotation(
                R0.unsqueeze(0).expand(seg_len, -1, -1),
                R1.unsqueeze(0).expand(seg_len, -1, -1),
                alpha,
            )
        else:
            # Piecewise constant: hold p0, R0 for the segment
            pos_traj[t:t + seg_len] = p0.unsqueeze(0).expand(seg_len, -1)
            rotmat_traj[t:t + seg_len] = R0.unsqueeze(0).expand(seg_len, -1, -1)

        t += seg_len

    rot6d_traj = rotmat_to_rot6d(rotmat_traj)
    return pos_traj, rot6d_traj


def generate_mime_trajectory_batch(
    num_trajectories: int,
    total_steps: int,
    sampling_interval_range: tuple[int, int],
    R_target_left: torch.Tensor,
    R_target_right: torch.Tensor,
    noise_deg: float = 30.0,
    smooth_ratio: float = 0.7,
    pos_min_left: Optional[torch.Tensor] = None,
    pos_max_left: Optional[torch.Tensor] = None,
    pos_min_right: Optional[torch.Tensor] = None,
    pos_max_right: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of bimanual mime trajectories.

    Args:
        num_trajectories: Number of trajectories.
        total_steps: Steps per trajectory.
        sampling_interval_range: (min, max) waypoint interval.
        R_target_left: [3, 3] target rotation for left arm.
        R_target_right: [3, 3] target rotation for right arm.
        noise_deg: Angular noise around targets.
        smooth_ratio: Fraction of smooth vs step trajectories.
        pos_min/max_left/right: Position bounds (defaults to MIME bounds).

    Returns:
        all_pos: [N, T, 2, 3]
        all_rot6d: [N, T, 2, 6]
    """
    if pos_min_left is None:
        pos_min_left = MIME_LEFT_POS_MIN
    if pos_max_left is None:
        pos_max_left = MIME_LEFT_POS_MAX
    if pos_min_right is None:
        pos_min_right = MIME_RIGHT_POS_MIN
    if pos_max_right is None:
        pos_max_right = MIME_RIGHT_POS_MAX

    num_smooth = round(num_trajectories * smooth_ratio)
    print(f"  Trajectory mix: {num_smooth} smooth + {num_trajectories - num_smooth} step")
    print(f"  Orientation noise: ±{noise_deg}° around target pose")

    all_pos = torch.zeros(num_trajectories, total_steps, 2, 3)
    all_rot6d = torch.zeros(num_trajectories, total_steps, 2, 6)

    t0 = time.time()
    for i in range(num_trajectories):
        interval = random.randint(*sampling_interval_range)
        num_waypoints = max(1, total_steps // interval)
        is_smooth = i < num_smooth

        # Left arm
        left_pos, left_rot6d = generate_mime_arm_trajectory(
            num_waypoints=num_waypoints,
            total_steps=total_steps,
            pos_min=pos_min_left,
            pos_max=pos_max_left,
            R_target=R_target_left,
            noise_deg=noise_deg,
            smooth=is_smooth,
        )

        # Right arm
        right_pos, right_rot6d = generate_mime_arm_trajectory(
            num_waypoints=num_waypoints,
            total_steps=total_steps,
            pos_min=pos_min_right,
            pos_max=pos_max_right,
            R_target=R_target_right,
            noise_deg=noise_deg,
            smooth=is_smooth,
        )

        all_pos[i, :, 0, :] = left_pos
        all_pos[i, :, 1, :] = right_pos
        all_rot6d[i, :, 0, :] = left_rot6d
        all_rot6d[i, :, 1, :] = right_rot6d

        if (i + 1) % 100 == 0 or i == num_trajectories - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"  [{i + 1}/{num_trajectories}] {rate:.1f} traj/s, elapsed {elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"Generated {num_trajectories} mime trajectories in {elapsed:.1f}s "
          f"({num_trajectories / elapsed:.1f} traj/s)")

    # Shuffle
    perm = torch.randperm(num_trajectories)
    all_pos = all_pos[perm]
    all_rot6d = all_rot6d[perm]

    return all_pos, all_rot6d


# ============================================================================
# CLI
# ============================================================================

_DEFAULT_SAMPLING_INTERVAL = (200, 500)



def _seed_everything(seed: int) -> None:
    """Seed every RNG the generator draws from (Python, NumPy, PyTorch incl. CUDA)."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate mixed trajectory dataset: FK + VLA + Mime poses."
    )
    parser.add_argument(
        "--num-trajectories", "-n", type=int, required=True,
        help="Total number of trajectories in the output dataset.",
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True,
        help="Output path for the .pt trajectory dataset.",
    )
    parser.add_argument(
        "--total-steps", type=int, default=1000,
        help="Steps per trajectory (default: 1000).",
    )
    parser.add_argument(
        "--sampling-interval", type=str, default="200-500",
        help="Waypoint interval as 'min-max' (default: '200-500').",
    )
    # Mix ratios
    parser.add_argument(
        "--fk-ratio", type=float, default=0.3,
        help="Fraction of FK trajectories sampled from Phase DE dataset (default: 0.3).",
    )
    parser.add_argument(
        "--vla-ratio", type=float, default=0.4,
        help="Fraction of VLA manipulation trajectories (default: 0.4).",
    )
    parser.add_argument(
        "--mime-ratio", type=float, default=0.3,
        help="Fraction of mime pose trajectories (default: 0.3).",
    )
    # VLA options
    parser.add_argument(
        "--vla-expand-pct", type=float, default=0.2,
        help="Percentage to expand VLA workspace bounds (default: 0.2 = 20%%).",
    )
    # Mime options
    parser.add_argument(
        "--pose-type", type=str, default="wall_touch",
        choices=list(POSE_REGISTRY.keys()),
        help="Mime pose type (default: wall_touch).",
    )
    parser.add_argument(
        "--orientation-noise-deg", type=float, default=20.0,
        help="Max angular deviation from target mime pose in degrees (default: 20). "
             "Reduced from 30 to keep wall-touch targets reachable (~4-5%% "
             "unreachable vs ~20%% at 30 deg with the old 0.45 m reach).",
    )
    # FK source
    parser.add_argument(
        "--fk-source", type=str, default="data/trajectories/arm_mixed_phaseDE_taskspace.pt",
        help="Path to FK trajectory source dataset (default: Phase DE).",
    )
    # General
    parser.add_argument(
        "--smooth-ratio", type=float, default=0.7,
        help="Fraction of smooth trajectories within VLA and mime batches (default: 0.7).",
    )
    parser.add_argument(
        "--robot-name", type=str, default="g1",
        help="Robot name in metadata (default: g1).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for Python, NumPy and PyTorch RNGs, so a dataset can be regenerated exactly (default: 0).",
    )
    return parser.parse_args()


def parse_interval(value: str) -> tuple[int, int]:
    if "-" in value:
        parts = value.split("-")
        return (int(parts[0]), int(parts[1]))
    v = int(value)
    return (v, v)


def main():
    args = parse_args()
    _seed_everything(args.seed)
    interval_range = parse_interval(args.sampling_interval)

    # Validate ratios
    total_ratio = args.fk_ratio + args.vla_ratio + args.mime_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        print(f"WARNING: ratios sum to {total_ratio:.3f}, normalizing to 1.0")
        args.fk_ratio /= total_ratio
        args.vla_ratio /= total_ratio
        args.mime_ratio /= total_ratio

    num_fk = round(args.num_trajectories * args.fk_ratio)
    num_vla = round(args.num_trajectories * args.vla_ratio)
    num_mime = args.num_trajectories - num_fk - num_vla  # remainder to avoid rounding issues

    R_left, _R_right_registry = POSE_REGISTRY[args.pose_type]
    # Derive the right-arm target as the exact sagittal reflection of the left
    # target (R_right = M R_left M, M = diag(1,-1,1)) rather than trusting the
    # hand-entered registry matrix. This guarantees the two arms are mirror-
    # symmetric and can never drift out of sync.
    _M = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=R_left.dtype))
    R_right = _M @ R_left @ _M

    print("=" * 60)
    print("VLA TRAJECTORY EXTENSION — 3-WAY MIX GENERATOR")
    print("=" * 60)
    print(f"  Total trajectories: {args.num_trajectories}")
    print(f"    FK:   {num_fk} ({args.fk_ratio*100:.0f}%) from {args.fk_source}")
    print(f"    VLA:  {num_vla} ({args.vla_ratio*100:.0f}%) expanded {int(args.vla_expand_pct*100)}%")
    print(f"    Mime: {num_mime} ({args.mime_ratio*100:.0f}%) pose={args.pose_type}, noise=±{args.orientation_noise_deg}°")
    print(f"  output:             {args.output}")
    print(f"  total_steps:        {args.total_steps}")
    print(f"  sampling_interval:  {interval_range}")
    print("=" * 60)

    T = args.total_steps
    parts_pos = []
    parts_rot6d = []

    # --- 1) FK trajectories: sample from Phase DE dataset ---
    if num_fk > 0:
        print(f"\n[1/3] Loading {num_fk} FK trajectories from {args.fk_source}...")
        fk_data = torch.load(args.fk_source, map_location="cpu", weights_only=True)
        fk_pos = fk_data["trajectory_pos"]
        fk_rot6d = fk_data["trajectory_rot6d"]
        N_fk_avail = fk_pos.shape[0]

        if num_fk <= N_fk_avail:
            fk_indices = torch.randperm(N_fk_avail)[:num_fk]
        else:
            fk_indices = torch.randint(0, N_fk_avail, (num_fk,))

        fk_pos_sampled = fk_pos[fk_indices]
        fk_rot6d_sampled = fk_rot6d[fk_indices]

        # Truncate or pad to match total_steps if needed
        T_fk = fk_pos_sampled.shape[1]
        if T_fk >= T:
            fk_pos_sampled = fk_pos_sampled[:, :T]
            fk_rot6d_sampled = fk_rot6d_sampled[:, :T]
        else:
            # Pad by repeating last frame
            pad_len = T - T_fk
            fk_pos_sampled = torch.cat([
                fk_pos_sampled,
                fk_pos_sampled[:, -1:].expand(-1, pad_len, -1, -1)
            ], dim=1)
            fk_rot6d_sampled = torch.cat([
                fk_rot6d_sampled,
                fk_rot6d_sampled[:, -1:].expand(-1, pad_len, -1, -1)
            ], dim=1)

        parts_pos.append(fk_pos_sampled)
        parts_rot6d.append(fk_rot6d_sampled)
        print(f"  Sampled {num_fk} FK trajectories (from {N_fk_avail} available)")

    # --- 2) VLA manipulation trajectories ---
    if num_vla > 0:
        print(f"\n[2/3] Generating {num_vla} VLA manipulation trajectories...")
        from tools.generate_vla_trajectories import (
            generate_trajectory_batch as vla_generate_batch,
            LEFT_EULER_MIN_DEG, LEFT_EULER_MAX_DEG,
            RIGHT_EULER_MIN_DEG, RIGHT_EULER_MAX_DEG,
        )
        import tools.generate_vla_trajectories as vla_mod

        # Expand VLA bounds
        expand = args.vla_expand_pct

        def expand_bounds(bmin, bmax, pct):
            center = (bmin + bmax) / 2.0
            half_range = (bmax - bmin) / 2.0
            return center - half_range * (1.0 + pct), center + half_range * (1.0 + pct)

        orig_lp_min, orig_lp_max = vla_mod.LEFT_POS_MIN.clone(), vla_mod.LEFT_POS_MAX.clone()
        orig_rp_min, orig_rp_max = vla_mod.RIGHT_POS_MIN.clone(), vla_mod.RIGHT_POS_MAX.clone()
        orig_le_min, orig_le_max = LEFT_EULER_MIN_DEG.clone(), LEFT_EULER_MAX_DEG.clone()
        orig_re_min, orig_re_max = RIGHT_EULER_MIN_DEG.clone(), RIGHT_EULER_MAX_DEG.clone()

        vla_mod.LEFT_POS_MIN, vla_mod.LEFT_POS_MAX = expand_bounds(orig_lp_min, orig_lp_max, expand)
        vla_mod.RIGHT_POS_MIN, vla_mod.RIGHT_POS_MAX = expand_bounds(orig_rp_min, orig_rp_max, expand)
        vla_mod.LEFT_EULER_MIN_DEG, vla_mod.LEFT_EULER_MAX_DEG = expand_bounds(orig_le_min, orig_le_max, expand)
        vla_mod.RIGHT_EULER_MIN_DEG, vla_mod.RIGHT_EULER_MAX_DEG = expand_bounds(orig_re_min, orig_re_max, expand)

        vla_pos, vla_rot6d = vla_generate_batch(
            num_trajectories=num_vla,
            total_steps=T,
            sampling_interval_range=interval_range,
            smooth_ratio=args.smooth_ratio,
        )

        # Restore original bounds
        vla_mod.LEFT_POS_MIN, vla_mod.LEFT_POS_MAX = orig_lp_min, orig_lp_max
        vla_mod.RIGHT_POS_MIN, vla_mod.RIGHT_POS_MAX = orig_rp_min, orig_rp_max
        vla_mod.LEFT_EULER_MIN_DEG, vla_mod.LEFT_EULER_MAX_DEG = orig_le_min, orig_le_max
        vla_mod.RIGHT_EULER_MIN_DEG, vla_mod.RIGHT_EULER_MAX_DEG = orig_re_min, orig_re_max

        parts_pos.append(vla_pos)
        parts_rot6d.append(vla_rot6d)

    # --- 3) Mime trajectories ---
    if num_mime > 0:
        print(f"\n[3/3] Generating {num_mime} mime trajectories (pose={args.pose_type})...")
        mime_pos, mime_rot6d = generate_mime_trajectory_batch(
            num_trajectories=num_mime,
            total_steps=T,
            sampling_interval_range=interval_range,
            R_target_left=R_left,
            R_target_right=R_right,
            noise_deg=args.orientation_noise_deg,
            smooth_ratio=args.smooth_ratio,
        )

        parts_pos.append(mime_pos)
        parts_rot6d.append(mime_rot6d)

    # --- Concatenate and shuffle ---
    all_pos = torch.cat(parts_pos, dim=0)
    all_rot6d = torch.cat(parts_rot6d, dim=0)

    perm = torch.randperm(all_pos.shape[0])
    all_pos = all_pos[perm]
    all_rot6d = all_rot6d[perm]

    print(f"\n  Final dataset: {all_pos.shape[0]} trajectories, {T} steps each")

    # --- Save ---
    metadata = {
        "total_steps": T,
        "sampling_interval": args.sampling_interval,
        "interpolation_method": "mixed_cosine_linear",
        "smooth_ratio": args.smooth_ratio,
        "reference_frame": "base",
        "num_trajectories": all_pos.shape[0],
        "robot_name": args.robot_name,
        "source": "vla_extension_3way_mix",
        "mix_ratios": {
            "fk": args.fk_ratio,
            "vla": args.vla_ratio,
            "mime": args.mime_ratio,
        },
        "mix_counts": {
            "fk": num_fk,
            "vla": num_vla,
            "mime": num_mime,
        },
        "fk_source": args.fk_source,
        "vla_expand_pct": args.vla_expand_pct,
        "mime_pose_type": args.pose_type,
        "mime_orientation_noise_deg": args.orientation_noise_deg,
        "mime_R_target_left": R_left.tolist(),
        "mime_R_target_right": R_right.tolist(),
        "mime_left_pos_bounds": [MIME_LEFT_POS_MIN.tolist(), MIME_LEFT_POS_MAX.tolist()],
        "mime_right_pos_bounds": [MIME_RIGHT_POS_MIN.tolist(), MIME_RIGHT_POS_MAX.tolist()],
    }

    dataset = {
        "trajectory_pos": all_pos,
        "trajectory_rot6d": all_rot6d,
        "metadata": metadata,
    }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(dataset, args.output)
    print(f"\nSaved to {args.output}")
    print(f"  trajectory_pos:   {list(all_pos.shape)}")
    print(f"  trajectory_rot6d: {list(all_rot6d.shape)}")
    print("\nDone.")


if __name__ == "__main__":
    main()
