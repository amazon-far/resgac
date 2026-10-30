#!/usr/bin/env python3
"""Offline trajectory generator for arm tracking.

Generates smooth arm trajectories offline by booting a minimal 1-env headless
simulator, reusing the ArmTrackingCommand sampling/FK/interpolation pipeline,
and saving the results to a .pt file for use with trajectory_mode="precomputed".

This script does NOT depend on the Tyro config system. It uses argparse and
directly constructs the minimal environment config via dataclasses.replace().

Usage:
    python tools/generate_arm_trajectories.py \
        --num-trajectories 10000 \
        --output data/trajectories/arm_smooth_10k.pt \
        --sampling-interval 300 \
        --reference-frame base
"""

import argparse
import os
import random
import sys
import time

from loguru import logger
logger.remove()
logger.add(sys.stderr, level="WARNING")

import torch
from dataclasses import replace

from holosoma.config_values.arm_tracking.g1.experiment import g1_arm_tracking
from holosoma.envs.arm_tracking.arm_tracking_manager import ArmTrackingManager
from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg



def _seed_everything(seed: int) -> None:
    """Seed every RNG the generator draws from (Python, NumPy, PyTorch incl. CUDA)."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate smooth arm trajectories offline for precomputed mode."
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
        "--sampling-interval", type=str, default="300",
        help="Steps between waypoints for smooth trajectories (default: 300). "
             "Use 'mixed' to uniformly sample from [200, 500] per batch.",
    )
    parser.add_argument(
        "--step-interval", type=str, default=None,
        help="Steps between waypoints for non-smooth (step) trajectories. "
             "Defaults to --sampling-interval if not set. "
             "Use 'mixed' to uniformly sample from [300, 500] per batch.",
    )
    parser.add_argument(
        "--interpolation-method", type=str, default="task_space",
        choices=["linear", "task_space"],
        help="Interpolation method (default: task_space). "
             "'task_space' uses SE(3) interpolation between FK'd waypoints. "
             "'linear' uses legacy joint-space interpolation with per-frame FK.",
    )
    parser.add_argument(
        "--reference-frame", type=str, default="base",
        choices=["base", "torso", "world"],
        help="Reference frame for EE poses (default: base).",
    )
    parser.add_argument(
        "--robot-name", type=str, default="g1",
        help="Robot name stored in metadata (default: g1).",
    )
    parser.add_argument(
        "--other-joint-bounds-weight", type=float, default=0.3,
        help="Sampling range weight for non-wrist joints (default: 0.3). "
             "Phase B uses 0.3, Phase C uses 0.7.",
    )
    parser.add_argument(
        "--smooth-ratio", type=float, default=0.7,
        help="Fraction of trajectories that use smooth interpolation (default: 0.7). "
             "The remaining fraction uses non-smooth (piecewise-constant) trajectories.",
    )
    parser.add_argument(
        "--phase-f", action="store_true", default=False,
        help="Phase F mode: mix 40%% full-arm-space FK trajectories + 60%% VLA task-space "
             "trajectories (with 20%% expanded workspace bounds).",
    )
    parser.add_argument(
        "--vla-ratio", type=float, default=0.6,
        help="Fraction of VLA trajectories in Phase F mode (default: 0.6).",
    )
    parser.add_argument(
        "--vla-expand-pct", type=float, default=0.2,
        help="Percentage to expand VLA workspace bounds in Phase F (default: 0.2 = 20%%).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for Python, NumPy and PyTorch RNGs, so a dataset can be regenerated exactly (default: 0).",
    )
    return parser.parse_args()


# Default ranges for "mixed" mode
_MIXED_SMOOTH_RANGE = (200, 500)
_MIXED_NONSMOOTH_RANGE = (300, 500)


def _parse_interval(value: str, default_range: tuple[int, int]) -> int | tuple[int, int]:
    """Parse an interval arg.

    Accepts:
      - "mixed"    -> the provided default (min, max) range
      - "min-max"  -> an explicit (min, max) range, e.g. "67-167"
      - "N"        -> a fixed interval
    """
    if value is not None and value.lower() == "mixed":
        return default_range
    if value is not None and "-" in value:
        lo, hi = value.split("-")
        return (int(lo), int(hi))
    return int(value)


def _sample_interval(interval: int | tuple[int, int]) -> int:
    """Return a fixed interval or sample uniformly from a (min, max) range."""
    if isinstance(interval, tuple):
        return random.randint(interval[0], interval[1])
    return interval


def build_env_config(args, trajectory_mode="smooth", sampling_interval=300):
    """Build a minimal environment config for trajectory generation.

    Uses the g1_arm_tracking experiment config as a base, overrides to
    1 env, headless, fixed base, and the specified trajectory mode.
    """
    # Build command config with the given trajectory mode
    arm_cmd_params = {
        "reference_frame": args.reference_frame,
        "trajectory_mode": trajectory_mode,
        "sampling_interval": sampling_interval,
        "interpolation_method": args.interpolation_method,
        "other_joint_bounds_weight": args.other_joint_bounds_weight,
    }
    arm_cmd_term = CommandTermCfg(
        func="holosoma.managers.command.terms.arm_tracking:ArmTrackingCommand",
        params=arm_cmd_params,
    )
    command_cfg = CommandManagerCfg(
        setup_terms={"arm_command": arm_cmd_term},
        reset_terms={"arm_command": arm_cmd_term},
        step_terms={"arm_command": arm_cmd_term},
    )

    config = replace(
        g1_arm_tracking,
        training=replace(
            g1_arm_tracking.training,
            num_envs=1000,
            headless=True,
        ),
        robot=replace(
            g1_arm_tracking.robot,
            asset=replace(
                g1_arm_tracking.robot.asset,
                fix_base_link=True,
            ),
        ),
        simulator=replace(
            g1_arm_tracking.simulator,
            config=replace(
                g1_arm_tracking.simulator.config,
                virtual_gantry=replace(
                    g1_arm_tracking.simulator.config.virtual_gantry,
                    enabled=False,
                ),
            ),
        ),
        command=command_cfg,
    )
    return config


def generate_trajectories(env, arm_cmd, num_trajectories, interval=None):
    """Generate N trajectories using batched environments.

    Args:
        env: The environment instance.
        arm_cmd: The ArmTrackingCommand instance.
        num_trajectories: Number of trajectories to generate.
        interval: Fixed int or (min, max) tuple for per-batch randomization.
            If None, uses arm_cmd.sampling_interval as-is.

    Returns:
        (all_pos, all_rot6d): tensors of shape [N, T, 2, 3] and [N, T, 2, 6]
    """
    total_steps = arm_cmd.total_steps
    num_envs = env.num_envs
    all_env_ids = torch.arange(num_envs, device=env.device)

    all_pos = torch.zeros((num_trajectories, total_steps, 2, 3), dtype=torch.float32)
    all_rot6d = torch.zeros((num_trajectories, total_steps, 2, 6), dtype=torch.float32)

    num_batches = (num_trajectories + num_envs - 1) // num_envs
    collected = 0

    t0 = time.time()
    for batch in range(num_batches):
        # Randomize interval per batch if mixed
        if interval is not None:
            sampled = _sample_interval(interval)
            arm_cmd.sampling_interval = sampled
            arm_cmd.num_waypoints = total_steps // sampled

        # Reset all envs — generates num_envs trajectories in parallel
        arm_cmd.reset(all_env_ids)

        # How many to keep from this batch
        remaining = num_trajectories - collected
        take = min(num_envs, remaining)

        # Copy from GPU to CPU
        all_pos[collected:collected + take] = arm_cmd.trajectory_pos[:take].cpu()
        all_rot6d[collected:collected + take] = arm_cmd.trajectory_rot6d[:take].cpu()
        collected += take

        elapsed = time.time() - t0
        rate = collected / elapsed if elapsed > 0 else 0
        print(f"  [{collected}/{num_trajectories}] {rate:.1f} traj/s, "
              f"elapsed {elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"Generated {num_trajectories} trajectories in {elapsed:.1f}s "
          f"({num_trajectories / elapsed:.1f} traj/s)")

    return all_pos, all_rot6d


def save_dataset(all_pos, all_rot6d, args, smooth_interval, step_interval):
    """Save the trajectory dataset to a .pt file with metadata."""
    N, T = all_pos.shape[0], all_pos.shape[1]

    metadata = {
        "total_steps": T,
        "sampling_interval": str(smooth_interval),
        "step_interval": str(step_interval),
        "interpolation_method": args.interpolation_method,
        "reference_frame": args.reference_frame,
        "num_trajectories": N,
        "robot_name": args.robot_name,
        "other_joint_bounds_weight": args.other_joint_bounds_weight,
        "smooth_ratio": args.smooth_ratio,
    }

    dataset = {
        "trajectory_pos": all_pos,
        "trajectory_rot6d": all_rot6d,
        "metadata": metadata,
    }

    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(dataset, args.output)
    print(f"Saved dataset to {args.output}")
    print(f"  trajectory_pos:   {list(all_pos.shape)}")
    print(f"  trajectory_rot6d: {list(all_rot6d.shape)}")
    print(f"  metadata: {metadata}")


def main():
    args = parse_args()
    _seed_everything(args.seed)

    # Parse interval args: int or (min, max) tuple for "mixed"
    smooth_interval = _parse_interval(args.sampling_interval, _MIXED_SMOOTH_RANGE)
    raw_step = args.step_interval if args.step_interval is not None else args.sampling_interval
    step_interval = _parse_interval(raw_step, _MIXED_NONSMOOTH_RANGE)

    # For env setup, use a concrete initial value
    init_sampling_interval = smooth_interval if isinstance(smooth_interval, int) else smooth_interval[0]

    print("=" * 60)
    print("OFFLINE ARM TRAJECTORY GENERATOR")
    print("=" * 60)
    print(f"  num_trajectories:     {args.num_trajectories}")
    print(f"  output:               {args.output}")
    print(f"  sampling_interval:    {smooth_interval}")
    print(f"  step_interval:        {step_interval}")
    print(f"  interpolation_method: {args.interpolation_method}")
    print(f"  reference_frame:      {args.reference_frame}")
    print(f"  robot_name:           {args.robot_name}")
    print(f"  other_joint_bounds:   {args.other_joint_bounds_weight}")
    print(f"  smooth_ratio:         {args.smooth_ratio}")
    print("=" * 60)

    num_smooth = round(args.num_trajectories * args.smooth_ratio)
    num_nonsmooth = args.num_trajectories - num_smooth
    print(f"\nTrajectory mix: {num_smooth} smooth (interval={smooth_interval}) "
          f"+ {num_nonsmooth} non-smooth (interval={step_interval})")

    # --- Phase F fast path: sample from Phase E + VLA, no sim needed ---
    if args.phase_f:
        # Add project root to path so tools module is importable
        _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _project_root not in sys.path:
            sys.path.insert(0, _project_root)

        from tools.generate_vla_trajectories import generate_trajectory_batch as vla_generate_batch
        from tools.generate_vla_trajectories import (
            LEFT_POS_MIN, LEFT_POS_MAX, RIGHT_POS_MIN, RIGHT_POS_MAX,
            LEFT_EULER_MIN_DEG, LEFT_EULER_MAX_DEG,
            RIGHT_EULER_MIN_DEG, RIGHT_EULER_MAX_DEG,
        )
        import tools.generate_vla_trajectories as vla_mod

        # Expand VLA workspace bounds by the specified percentage
        expand = args.vla_expand_pct
        def expand_bounds(bmin, bmax, pct):
            center = (bmin + bmax) / 2.0
            half_range = (bmax - bmin) / 2.0
            return center - half_range * (1.0 + pct), center + half_range * (1.0 + pct)

        vla_mod.LEFT_POS_MIN, vla_mod.LEFT_POS_MAX = expand_bounds(LEFT_POS_MIN, LEFT_POS_MAX, expand)
        vla_mod.RIGHT_POS_MIN, vla_mod.RIGHT_POS_MAX = expand_bounds(RIGHT_POS_MIN, RIGHT_POS_MAX, expand)
        vla_mod.LEFT_EULER_MIN_DEG, vla_mod.LEFT_EULER_MAX_DEG = expand_bounds(LEFT_EULER_MIN_DEG, LEFT_EULER_MAX_DEG, expand)
        vla_mod.RIGHT_EULER_MIN_DEG, vla_mod.RIGHT_EULER_MAX_DEG = expand_bounds(RIGHT_EULER_MIN_DEG, RIGHT_EULER_MAX_DEG, expand)

        # Compute counts: total output = num_trajectories, split by vla_ratio
        total_target = args.num_trajectories
        num_vla = round(total_target * args.vla_ratio)
        num_fk = total_target - num_vla

        print(f"\n[Phase F] Mixing {num_fk} FK trajectories (40%) + {num_vla} VLA trajectories (60%)")
        print(f"  VLA bounds expanded by {int(expand * 100)}%")

        # Sample FK trajectories from Phase DE dataset
        phase_e_path = "data/trajectories/arm_mixed_phaseDE_taskspace.pt"
        print(f"  Loading FK trajectories from Phase DE: {phase_e_path}")
        phase_e_data = torch.load(phase_e_path, map_location="cpu", weights_only=True)
        fk_pos = phase_e_data["trajectory_pos"]
        fk_rot6d = phase_e_data["trajectory_rot6d"]

        # Randomly sample num_fk trajectories (with replacement if needed)
        N_e = fk_pos.shape[0]
        if num_fk <= N_e:
            fk_indices = torch.randperm(N_e)[:num_fk]
        else:
            fk_indices = torch.randint(0, N_e, (num_fk,))
        all_pos = fk_pos[fk_indices]
        all_rot6d = fk_rot6d[fk_indices]

        # Generate VLA trajectories
        T = all_pos.shape[1]
        vla_pos, vla_rot6d = vla_generate_batch(
            num_trajectories=num_vla,
            total_steps=T,
            sampling_interval_range=_MIXED_SMOOTH_RANGE,
            smooth_ratio=0.7,
        )

        # Concatenate and shuffle
        all_pos = torch.cat([all_pos, vla_pos], dim=0)
        all_rot6d = torch.cat([all_rot6d, vla_rot6d], dim=0)

        perm = torch.randperm(all_pos.shape[0])
        all_pos = all_pos[perm]
        all_rot6d = all_rot6d[perm]

        print(f"  Final dataset: {all_pos.shape[0]} trajectories")

        # Save
        save_dataset(all_pos, all_rot6d, args, smooth_interval, step_interval)
        print("\nDone.")
        return

    # Build config and boot environment (smooth first)
    print("\nBooting minimal environment for FK computation...")
    try:
        config = build_env_config(args, trajectory_mode="smooth",
                                  sampling_interval=init_sampling_interval)

        from holosoma.utils.eval_utils import init_sim_imports
        from holosoma.config_types.env import get_tyro_env_config

        simulation_app = init_sim_imports(config)
        tyro_env_config = get_tyro_env_config(config)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env = ArmTrackingManager(tyro_env_config, device=device)
        env.reset_all()
    except Exception as exc:
        print(f"Error: Failed to initialize environment: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Environment ready.\n")

    # Get the arm command term
    arm_cmd = env.command_manager.get_state("arm_command")
    if arm_cmd is None:
        print("Error: arm_command state not found in command manager.", file=sys.stderr)
        sys.exit(1)

    total_steps = arm_cmd.total_steps

    # --- Generate smooth trajectories ---
    all_pos_parts = []
    all_rot6d_parts = []

    if num_smooth > 0:
        print(f"\nGenerating {num_smooth} smooth trajectories "
              f"(total_steps={total_steps}, interval={smooth_interval})...\n")
        arm_cmd.trajectory_mode = "smooth"
        pos, rot6d = generate_trajectories(env, arm_cmd, num_smooth,
                                           interval=smooth_interval)
        all_pos_parts.append(pos)
        all_rot6d_parts.append(rot6d)

    # --- Generate non-smooth trajectories ---
    if num_nonsmooth > 0:
        print(f"\nGenerating {num_nonsmooth} non-smooth trajectories "
              f"(interval={step_interval})...\n")
        arm_cmd.trajectory_mode = "non_smooth"
        pos, rot6d = generate_trajectories(env, arm_cmd, num_nonsmooth,
                                           interval=step_interval)
        all_pos_parts.append(pos)
        all_rot6d_parts.append(rot6d)

    # Concatenate and shuffle
    if len(all_pos_parts) > 1:
        max_T = max(p.shape[1] for p in all_pos_parts)
        padded_pos = []
        padded_rot6d = []
        for p, r in zip(all_pos_parts, all_rot6d_parts):
            T = p.shape[1]
            if T < max_T:
                pad_pos = p[:, -1:].expand(-1, max_T - T, -1, -1)
                pad_rot = r[:, -1:].expand(-1, max_T - T, -1, -1)
                p = torch.cat([p, pad_pos], dim=1)
                r = torch.cat([r, pad_rot], dim=1)
            padded_pos.append(p)
            padded_rot6d.append(r)
        all_pos = torch.cat(padded_pos, dim=0)
        all_rot6d = torch.cat(padded_rot6d, dim=0)
    else:
        all_pos = all_pos_parts[0]
        all_rot6d = all_rot6d_parts[0]

    perm = torch.randperm(all_pos.shape[0])
    all_pos = all_pos[perm]
    all_rot6d = all_rot6d[perm]

    # Save
    save_dataset(all_pos, all_rot6d, args, smooth_interval, step_interval)

    # Cleanup
    try:
        from holosoma.utils.sim_utils import close_simulation_app
        close_simulation_app(simulation_app)
    except Exception:
        pass

    print("\nDone.")


if __name__ == "__main__":
    main()
