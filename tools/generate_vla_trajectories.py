#!/usr/bin/env python3
"""Offline VLA-style trajectory generator for arm tracking.

Generates smooth end-effector trajectories in the pelvis (base) frame inside
a fixed manipulation workspace (the bounds and orientation ranges below,
measured from teleoperated manipulation sessions). Outputs the same .pt
format as generate_arm_trajectories.py for use with trajectory_mode="precomputed".

Position interpolation: random mix of cosine and linear per segment.
Rotation interpolation: Lie algebra (log-map on SO(3)), random mix of cosine
    and linear per segment.

Usage:
    python tools/generate_vla_trajectories.py \
        --num-trajectories 10000 \
        --output data/trajectories/vla_smooth_10k.pt \
        --total-steps 1000 \
        --sampling-interval 200-500
"""

import argparse
import math
import os
import random
import sys
import time

import torch
import numpy as np


# ============================================================================
# Manipulation workspace bounds (pelvis frame)
# ============================================================================

# Left arm position bounds
LEFT_POS_MIN = torch.tensor([0.13, 0.05, 0.17])
LEFT_POS_MAX = torch.tensor([0.34, 0.27, 0.39])

# Right arm: mirror Y axis
RIGHT_POS_MIN = torch.tensor([0.13, -0.27, 0.17])
RIGHT_POS_MAX = torch.tensor([0.34, -0.05, 0.39])

# Orientation bounds (Euler XYZ in degrees) — left arm
LEFT_EULER_MIN_DEG = torch.tensor([71.0, -10.0, -20.0])
LEFT_EULER_MAX_DEG = torch.tensor([99.0, 44.0, 15.0])

# Right arm orientation: roll mirrored around 90° (left [71,99] → right [81,109])
RIGHT_EULER_MIN_DEG = torch.tensor([81.0, -10.0, -15.0])
RIGHT_EULER_MAX_DEG = torch.tensor([109.0, 44.0, 20.0])


# ============================================================================
# Rotation utilities (pure torch, no sim dependency)
# ============================================================================

def euler_xyz_to_rotmat(euler_deg: torch.Tensor) -> torch.Tensor:
    """Convert Euler XYZ angles (degrees) to rotation matrices.

    Args:
        euler_deg: [..., 3] roll, pitch, yaw in degrees.

    Returns:
        rotmat: [..., 3, 3]
    """
    rad = euler_deg * (math.pi / 180.0)
    cx, cy, cz = rad[..., 0].cos(), rad[..., 1].cos(), rad[..., 2].cos()
    sx, sy, sz = rad[..., 0].sin(), rad[..., 1].sin(), rad[..., 2].sin()

    # R = Rz @ Ry @ Rx (extrinsic XYZ = intrinsic ZYX)
    r00 = cy * cz
    r01 = sx * sy * cz - cx * sz
    r02 = cx * sy * cz + sx * sz
    r10 = cy * sz
    r11 = sx * sy * sz + cx * cz
    r12 = cx * sy * sz - sx * cz
    r20 = -sy
    r21 = sx * cy
    r22 = cx * cy

    rotmat = torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)
    return rotmat


def rotmat_to_rot6d(rotmat: torch.Tensor) -> torch.Tensor:
    """Extract first two columns of rotation matrix as 6D representation.

    Args:
        rotmat: [..., 3, 3]

    Returns:
        rot6d: [..., 6] — first two columns flattened row-wise: [r00,r10,r20, r01,r11,r21]
    """
    # rot6d format: first 3 = first column (x-axis), next 3 = second column (y-axis)
    col0 = rotmat[..., :, 0]  # [..., 3]
    col1 = rotmat[..., :, 1]  # [..., 3]
    return torch.cat([col0, col1], dim=-1)


def rot6d_to_rotmat(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation to 3x3 rotation matrix via Gram-Schmidt.

    Args:
        rot6d: [..., 6]

    Returns:
        rotmat: [..., 3, 3]
    """
    x = rot6d[..., :3]
    y = rot6d[..., 3:6]

    x = x / torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-8)
    y = y - torch.sum(x * y, dim=-1, keepdim=True) * x
    y = y / torch.norm(y, dim=-1, keepdim=True).clamp(min=1e-8)
    z = torch.cross(x, y, dim=-1)

    return torch.stack([x, y, z], dim=-1)


def rotmat_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithmic map SO(3) -> so(3). Returns axis-angle vector [..., 3].

    Args:
        R: [..., 3, 3] rotation matrices.

    Returns:
        log_R: [..., 3] axis-angle vectors.
    """
    # theta = arccos((trace(R) - 1) / 2)
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)  # [...,]

    # Skew-symmetric part: (R - R^T) / (2 sin(theta))
    skew = R - R.transpose(-2, -1)  # [..., 3, 3]
    # Extract vector from skew: [skew[2,1], skew[0,2], skew[1,0]]
    vec = torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1)

    # Handle small angles (theta ~ 0): use Taylor expansion
    small = theta.abs() < 1e-6
    sin_theta = torch.sin(theta).clamp(min=1e-8)
    scale = theta / (2.0 * sin_theta)

    # For small angles, scale ~ 0.5
    scale = torch.where(small, torch.ones_like(scale) * 0.5, scale)

    return vec * scale.unsqueeze(-1)


def rotmat_exp(omega: torch.Tensor) -> torch.Tensor:
    """Exponential map so(3) -> SO(3). Rodrigues' formula.

    Args:
        omega: [..., 3] axis-angle vectors.

    Returns:
        R: [..., 3, 3] rotation matrices.
    """
    theta = torch.norm(omega, dim=-1, keepdim=True).clamp(min=1e-8)  # [..., 1]
    axis = omega / theta  # [..., 3]

    # Skew-symmetric matrix from axis
    zero = torch.zeros_like(theta[..., 0])
    ax, ay, az = axis[..., 0], axis[..., 1], axis[..., 2]
    K = torch.stack([
        torch.stack([zero, -az, ay], dim=-1),
        torch.stack([az, zero, -ax], dim=-1),
        torch.stack([-ay, ax, zero], dim=-1),
    ], dim=-2)  # [..., 3, 3]

    theta_sq = theta.unsqueeze(-1)  # [..., 1, 1]
    sin_t = torch.sin(theta_sq)
    cos_t = torch.cos(theta_sq)

    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    R = I + sin_t * K + (1.0 - cos_t) * (K @ K)

    # Handle near-zero rotations
    small = (theta < 1e-6).squeeze(-1)
    if small.any():
        R[small] = I[small] + K[small]

    return R


# ============================================================================
# Interpolation utilities
# ============================================================================

def cosine_alpha(t: torch.Tensor) -> torch.Tensor:
    """Cosine interpolation factor: maps [0,1] -> [0,1] with smooth ease."""
    return 0.5 * (1.0 - torch.cos(t * math.pi))


def mixed_interpolation(alpha_linear: torch.Tensor, use_cosine: bool) -> torch.Tensor:
    """Return interpolation alpha — either linear or cosine."""
    if use_cosine:
        return cosine_alpha(alpha_linear)
    return alpha_linear


def interpolate_position(p0: torch.Tensor, p1: torch.Tensor,
                         alpha: torch.Tensor) -> torch.Tensor:
    """Interpolate positions: (1-alpha)*p0 + alpha*p1.

    Args:
        p0, p1: [..., 3]
        alpha: [...] or scalar

    Returns:
        [..., 3]
    """
    if alpha.dim() < p0.dim():
        alpha = alpha.unsqueeze(-1)
    return (1.0 - alpha) * p0 + alpha * p1


def interpolate_rotation(R0: torch.Tensor, R1: torch.Tensor,
                         alpha: torch.Tensor) -> torch.Tensor:
    """Interpolate rotations via Lie algebra: R0 @ exp(alpha * log(R0^T @ R1)).

    Args:
        R0, R1: [..., 3, 3] rotation matrices.
        alpha: [...] interpolation factor in [0, 1].

    Returns:
        R_interp: [..., 3, 3]
    """
    # Relative rotation: R0^T @ R1
    R_rel = R0.transpose(-2, -1) @ R1  # [..., 3, 3]
    omega = rotmat_log(R_rel)  # [..., 3]

    # Scale by alpha
    if alpha.dim() < omega.dim():
        alpha = alpha.unsqueeze(-1)
    omega_scaled = alpha * omega

    # Apply: R0 @ exp(alpha * log(R0^T R1))
    R_interp = R0 @ rotmat_exp(omega_scaled)
    return R_interp


# ============================================================================
# Waypoint sampling
# ============================================================================

def sample_position(n: int, pos_min: torch.Tensor, pos_max: torch.Tensor) -> torch.Tensor:
    """Sample n random positions uniformly within bounds.

    Returns: [n, 3]
    """
    return pos_min + (pos_max - pos_min) * torch.rand(n, 3)


def sample_rotation(n: int, euler_min_deg: torch.Tensor,
                    euler_max_deg: torch.Tensor) -> torch.Tensor:
    """Sample n random rotations uniformly in Euler XYZ bounds.

    Returns: [n, 3, 3] rotation matrices.
    """
    euler = euler_min_deg + (euler_max_deg - euler_min_deg) * torch.rand(n, 3)
    return euler_xyz_to_rotmat(euler)


# Sagittal (X-Z plane) reflection matrix: negates the Y axis.
_SAGITTAL_M = torch.diag(torch.tensor([1.0, -1.0, 1.0]))


def reflect_trajectory_sagittal(
    pos: torch.Tensor, rot6d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reflect a single-arm trajectory across the sagittal (X-Z) plane.

    The raw teleop data records only the LEFT arm. The RIGHT arm is the mirror
    image of the left across the robot's sagittal plane. A correct reflection
    must transform BOTH position and orientation:

        p' = M p                       (negate Y position)
        R' = M R M,   M = diag(1,-1,1) (proper reflection, det stays +1)

    In rot6d terms (first two columns c0, c1 of R):
        c0' = M c0
        c1' = -M c1

    This negates the roll and yaw of the orientation while preserving pitch,
    unlike the previous incorrect mirror (flip roll around 90°, keep yaw sign)
    which produced physically unreachable right-wrist orientations.

    Args:
        pos: [T, 3] left-arm positions (pelvis frame).
        rot6d: [T, 6] left-arm orientations.

    Returns:
        (pos_reflected [T, 3], rot6d_reflected [T, 6])
    """
    M = _SAGITTAL_M.to(pos.dtype)

    pos_r = pos.clone()
    pos_r[..., 1] *= -1.0

    R = rot6d_to_rotmat(rot6d)          # [T, 3, 3]
    R_r = M @ R @ M                     # [T, 3, 3]
    rot6d_r = rotmat_to_rot6d(R_r)      # [T, 6]
    return pos_r, rot6d_r


# ============================================================================
# Trajectory generation
# ============================================================================

def generate_single_arm_trajectory(
    num_waypoints: int,
    total_steps: int,
    pos_min: torch.Tensor,
    pos_max: torch.Tensor,
    euler_min_deg: torch.Tensor,
    euler_max_deg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a smooth trajectory for one arm.

    Samples waypoints within the workspace, then interpolates between them
    using a random mix of cosine and linear interpolation per segment.

    Args:
        num_waypoints: Number of waypoints to sample.
        total_steps: Total trajectory length in steps.
        pos_min, pos_max: Position bounds [3].
        euler_min_deg, euler_max_deg: Euler angle bounds [3] in degrees.

    Returns:
        pos_traj: [total_steps, 3]
        rot6d_traj: [total_steps, 6]
    """
    # Sample all waypoints (including the first one) within workspace
    all_pos = sample_position(num_waypoints + 1, pos_min, pos_max)  # [W+1, 3]
    all_rotmat = sample_rotation(num_waypoints + 1, euler_min_deg, euler_max_deg)  # [W+1, 3, 3]

    # Generate random time intervals for each segment
    num_segments = num_waypoints  # between consecutive waypoints
    # Random durations, then normalize to total_steps
    raw_durations = torch.rand(num_segments) + 0.5  # [0.5, 1.5] range
    durations = (raw_durations / raw_durations.sum() * total_steps).long()
    # Fix rounding to exactly total_steps
    durations[-1] += total_steps - durations.sum()

    # Build trajectory by interpolating each segment
    pos_traj = torch.zeros(total_steps, 3)
    rotmat_traj = torch.zeros(total_steps, 3, 3)

    t = 0
    for seg in range(num_segments):
        seg_len = durations[seg].item()
        if seg_len <= 0:
            continue

        p0 = all_pos[seg]
        p1 = all_pos[seg + 1]
        R0 = all_rotmat[seg]
        R1 = all_rotmat[seg + 1]

        # Randomly choose cosine or linear for this segment
        use_cosine = random.random() < 0.5

        alpha_linear = torch.linspace(0.0, 1.0, seg_len)
        alpha = mixed_interpolation(alpha_linear, use_cosine)

        # Position interpolation
        pos_traj[t:t + seg_len] = interpolate_position(
            p0.unsqueeze(0).expand(seg_len, -1),
            p1.unsqueeze(0).expand(seg_len, -1),
            alpha,
        )

        # Rotation interpolation via Lie algebra
        R0_exp = R0.unsqueeze(0).expand(seg_len, -1, -1)
        R1_exp = R1.unsqueeze(0).expand(seg_len, -1, -1)
        rotmat_traj[t:t + seg_len] = interpolate_rotation(R0_exp, R1_exp, alpha)

        t += seg_len

    # Convert rotmat trajectory to rot6d
    rot6d_traj = rotmat_to_rot6d(rotmat_traj)  # [total_steps, 6]

    return pos_traj, rot6d_traj


def generate_single_arm_step_trajectory(
    num_waypoints: int,
    total_steps: int,
    pos_min: torch.Tensor,
    pos_max: torch.Tensor,
    euler_min_deg: torch.Tensor,
    euler_max_deg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a piecewise-constant (step) trajectory for one arm.

    Each waypoint is held constant for a random duration — no interpolation.

    Args:
        num_waypoints: Number of waypoints to sample.
        total_steps: Total trajectory length in steps.
        pos_min, pos_max: Position bounds [3].
        euler_min_deg, euler_max_deg: Euler angle bounds [3] in degrees.

    Returns:
        pos_traj: [total_steps, 3]
        rot6d_traj: [total_steps, 6]
    """
    # Sample waypoints
    wp_pos = sample_position(num_waypoints, pos_min, pos_max)  # [W, 3]
    wp_rotmat = sample_rotation(num_waypoints, euler_min_deg, euler_max_deg)  # [W, 3, 3]

    # Random hold durations, normalized to total_steps
    raw_durations = torch.rand(num_waypoints) + 0.5
    durations = (raw_durations / raw_durations.sum() * total_steps).long()
    durations[-1] += total_steps - durations.sum()

    # Build piecewise-constant trajectory
    pos_traj = torch.zeros(total_steps, 3)
    rot6d_traj = torch.zeros(total_steps, 6)

    t = 0
    for w in range(num_waypoints):
        seg_len = durations[w].item()
        if seg_len <= 0:
            continue
        pos_traj[t:t + seg_len] = wp_pos[w].unsqueeze(0).expand(seg_len, -1)
        rot6d_traj[t:t + seg_len] = rotmat_to_rot6d(wp_rotmat[w:w + 1]).expand(seg_len, -1)
        t += seg_len

    return pos_traj, rot6d_traj


def generate_trajectory_batch(
    num_trajectories: int,
    total_steps: int,
    sampling_interval_range: tuple[int, int],
    smooth_ratio: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of bimanual trajectories (mixed smooth + step).

    Args:
        num_trajectories: Number of trajectories to generate.
        total_steps: Steps per trajectory.
        sampling_interval_range: (min, max) for random waypoint interval.
        smooth_ratio: Fraction of smooth trajectories (default 0.7).

    Returns:
        all_pos: [N, T, 2, 3]
        all_rot6d: [N, T, 2, 6]
    """
    num_smooth = round(num_trajectories * smooth_ratio)
    num_step = num_trajectories - num_smooth
    print(f"  Trajectory mix: {num_smooth} smooth + {num_step} step")

    all_pos = torch.zeros(num_trajectories, total_steps, 2, 3)
    all_rot6d = torch.zeros(num_trajectories, total_steps, 2, 6)

    t0 = time.time()
    for i in range(num_trajectories):
        # Random sampling interval for this trajectory
        interval = random.randint(*sampling_interval_range)
        num_waypoints = max(1, total_steps // interval)

        is_smooth = i < num_smooth

        if is_smooth:
            gen_fn = generate_single_arm_trajectory
        else:
            gen_fn = generate_single_arm_step_trajectory

        # Left arm (from the recorded left-arm workspace statistics).
        left_pos, left_rot6d = gen_fn(
            num_waypoints=num_waypoints,
            total_steps=total_steps,
            pos_min=LEFT_POS_MIN,
            pos_max=LEFT_POS_MAX,
            euler_min_deg=LEFT_EULER_MIN_DEG,
            euler_max_deg=LEFT_EULER_MAX_DEG,
        )

        # Right arm: the raw teleop data records only the left arm. Rather than
        # sample the right arm from hand-mirrored Euler bounds (which produced
        # physically unreachable wrist orientations), generate an INDEPENDENT
        # trajectory in the LEFT frame, then reflect it across the sagittal
        # plane. This preserves left/right independence (the arms are not a
        # coupled mirror pair) while guaranteeing feasible right-arm targets:
        #   p' = M p,  R' = M R M,  M = diag(1, -1, 1).
        right_src_pos, right_src_rot6d = gen_fn(
            num_waypoints=num_waypoints,
            total_steps=total_steps,
            pos_min=LEFT_POS_MIN,
            pos_max=LEFT_POS_MAX,
            euler_min_deg=LEFT_EULER_MIN_DEG,
            euler_max_deg=LEFT_EULER_MAX_DEG,
        )
        right_pos, right_rot6d = reflect_trajectory_sagittal(
            right_src_pos, right_src_rot6d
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
    print(f"Generated {num_trajectories} trajectories in {elapsed:.1f}s "
          f"({num_trajectories / elapsed:.1f} traj/s)")

    # Shuffle so smooth and step are interleaved
    perm = torch.randperm(num_trajectories)
    all_pos = all_pos[perm]
    all_rot6d = all_rot6d[perm]

    return all_pos, all_rot6d


# ============================================================================
# CLI
# ============================================================================


def _seed_everything(seed: int) -> None:
    """Seed every RNG the generator draws from (Python, NumPy, PyTorch incl. CUDA)."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate VLA-style EE trajectories offline for precomputed mode."
    )
    parser.add_argument(
        "--num-trajectories", "-n", type=int, required=True,
        help="Number of trajectories to generate.",
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True,
        help="Output path for the .pt trajectory dataset file.",
    )
    parser.add_argument(
        "--total-steps", type=int, default=1000,
        help="Total steps per trajectory (default: 1000, matches max_episode_length).",
    )
    parser.add_argument(
        "--sampling-interval", type=str, default="200-500",
        help="Waypoint interval range as 'min-max' or fixed int (default: '200-500').",
    )
    parser.add_argument(
        "--reference-frame", type=str, default="base",
        choices=["base"],
        help="Reference frame for EE poses (default: base). VLA data is in pelvis frame.",
    )
    parser.add_argument(
        "--robot-name", type=str, default="g1",
        help="Robot name stored in metadata (default: g1).",
    )
    parser.add_argument(
        "--smooth-ratio", type=float, default=0.7,
        help="Fraction of smooth trajectories (default: 0.7). Remainder are step (piecewise-constant).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for Python, NumPy and PyTorch RNGs, so a dataset can be regenerated exactly (default: 0).",
    )
    return parser.parse_args()


def parse_interval(value: str) -> tuple[int, int]:
    """Parse interval string: 'min-max' or single int."""
    if "-" in value:
        parts = value.split("-")
        return (int(parts[0]), int(parts[1]))
    v = int(value)
    return (v, v)


def generate_vla_trajectories(
    num_trajectories: int,
    output: str,
    total_steps: int = 1000,
    sampling_interval: str = "200-500",
    smooth_ratio: float = 0.7,
    reference_frame: str = "base",
    robot_name: str = "g1",
) -> dict:
    """Generate VLA-style EE trajectories and save to a .pt file.

    Args:
        num_trajectories: Number of trajectories to generate.
        output: Output path for the .pt trajectory dataset file.
        total_steps: Steps per trajectory (default: 1000).
        sampling_interval: Waypoint interval as 'min-max' or fixed int string (default: '200-500').
        smooth_ratio: Fraction of smooth trajectories (default: 0.7). Remainder are step.
        reference_frame: Reference frame for EE poses (default: 'base').
        robot_name: Robot name stored in metadata (default: 'g1').

    Returns:
        The saved dataset dictionary with keys: trajectory_pos, trajectory_rot6d, metadata.
    """
    interval_range = parse_interval(sampling_interval)

    print("=" * 60)
    print("OFFLINE VLA TRAJECTORY GENERATOR")
    print("=" * 60)
    print(f"  num_trajectories:   {num_trajectories}")
    print(f"  output:             {output}")
    print(f"  total_steps:        {total_steps}")
    print(f"  sampling_interval:  {interval_range}")
    print(f"  smooth_ratio:       {smooth_ratio}")
    print(f"  reference_frame:    {reference_frame}")
    print(f"  robot_name:         {robot_name}")
    print("=" * 60)
    print(f"\n  Left  pos bounds: X[{LEFT_POS_MIN[0]:.2f}, {LEFT_POS_MAX[0]:.2f}] "
          f"Y[{LEFT_POS_MIN[1]:.2f}, {LEFT_POS_MAX[1]:.2f}] "
          f"Z[{LEFT_POS_MIN[2]:.2f}, {LEFT_POS_MAX[2]:.2f}]")
    print(f"  Right pos bounds: X[{RIGHT_POS_MIN[0]:.2f}, {RIGHT_POS_MAX[0]:.2f}] "
          f"Y[{RIGHT_POS_MIN[1]:.2f}, {RIGHT_POS_MAX[1]:.2f}] "
          f"Z[{RIGHT_POS_MIN[2]:.2f}, {RIGHT_POS_MAX[2]:.2f}]")
    print(f"  Left  rot bounds: Roll[{LEFT_EULER_MIN_DEG[0]:.0f}°, {LEFT_EULER_MAX_DEG[0]:.0f}°] "
          f"Pitch[{LEFT_EULER_MIN_DEG[1]:.0f}°, {LEFT_EULER_MAX_DEG[1]:.0f}°] "
          f"Yaw[{LEFT_EULER_MIN_DEG[2]:.0f}°, {LEFT_EULER_MAX_DEG[2]:.0f}°]")
    print()

    # Generate
    all_pos, all_rot6d = generate_trajectory_batch(
        num_trajectories=num_trajectories,
        total_steps=total_steps,
        sampling_interval_range=interval_range,
        smooth_ratio=smooth_ratio,
    )

    # Save in same format as generate_arm_trajectories.py
    metadata = {
        "total_steps": total_steps,
        "sampling_interval": sampling_interval,
        "interpolation_method": "mixed_cosine_linear",
        "smooth_ratio": smooth_ratio,
        "reference_frame": reference_frame,
        "num_trajectories": num_trajectories,
        "robot_name": robot_name,
        "source": "vla_workspace_statistics",
        "left_pos_bounds": [LEFT_POS_MIN.tolist(), LEFT_POS_MAX.tolist()],
        "right_pos_bounds": [RIGHT_POS_MIN.tolist(), RIGHT_POS_MAX.tolist()],
        "left_euler_bounds_deg": [LEFT_EULER_MIN_DEG.tolist(), LEFT_EULER_MAX_DEG.tolist()],
        "right_euler_bounds_deg": [RIGHT_EULER_MIN_DEG.tolist(), RIGHT_EULER_MAX_DEG.tolist()],
    }

    dataset = {
        "trajectory_pos": all_pos,
        "trajectory_rot6d": all_rot6d,
        "metadata": metadata,
    }

    out_dir = os.path.dirname(output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(dataset, output)
    print(f"\nSaved dataset to {output}")
    print(f"  trajectory_pos:   {list(all_pos.shape)}")
    print(f"  trajectory_rot6d: {list(all_rot6d.shape)}")
    print(f"  metadata: {metadata}")
    print("\nDone.")

    return dataset


def main():
    args = parse_args()
    _seed_everything(args.seed)
    generate_vla_trajectories(
        num_trajectories=args.num_trajectories,
        output=args.output,
        total_steps=args.total_steps,
        sampling_interval=args.sampling_interval,
        smooth_ratio=args.smooth_ratio,
        reference_frame=args.reference_frame,
        robot_name=args.robot_name,
    )


if __name__ == "__main__":
    main()
