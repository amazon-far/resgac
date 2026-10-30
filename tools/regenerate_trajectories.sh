#!/bin/bash
# Generate the three precomputed arm-tracking trajectory datasets the v19 /
# v19_fixed recipes train on (src/holosoma/holosoma/recipes/catalog.py):
#
#   data/trajectories/arm_smooth_phaseB.pt                    Phase B
#   data/trajectories/arm_mixed_phaseDE_taskspace_balanced.pt Phases DE and F
#   data/trajectories/arm_mixed_phaseF_mime_balanced.pt       Teleop phase
#
# They are large (~7.2 GB each), so they are generated, not distributed.
#
# THE VALUES BELOW ARE THE ONES THE RELEASED POLICIES WERE TRAINED WITH. Several
# are not the script defaults:
#
#   * Phase B uses `--interpolation-method linear` (the script default is
#     task_space) and `--smooth-ratio 0.7`.
#   * Both _balanced datasets use `--sampling-interval 70-400`, well below the
#     script's `mixed` preset of 200-500. The interval sets waypoint spacing
#     and therefore hand speed; this wider, faster-inclusive range is what
#     "balanced" refers to (a balanced trajectory-speed distribution).
#   * The teleop dataset is built by generate_vla_trajectories_extension.py
#     (a 3-way FK/VLA/mime mix), NOT by `generate_arm_trajectories.py --phase-f`.
#
# Every generator takes --seed (default 0). The datasets the released policies
# were trained on predate the option, so a regenerated dataset is a fresh draw
# from the same distribution, not a byte-identical copy.
#
# NOTHING VALIDATES THESE AT TRAIN TIME
# -------------------------------------
# ArmTrackingCommand._validate_trajectory_dataset checks only the tensor
# shapes, `total_steps` (against env max_episode_length) and `reference_frame`.
# `other_joint_bounds_weight`, `smooth_ratio` and `sampling_interval` are
# written into the file's metadata but never checked, and in `precomputed`
# mode the env's own `other_joint_bounds_weight` is never consulted -- the
# workspace range is baked into the file at generation time. A dataset built
# with the wrong range therefore trains silently and wrongly. Get these right
# here; they cannot be corrected later with a CLI override.
#
# OUTPUT FORMAT
#   trajectory_pos:   [N=100000, T=1000, 2, 3]   (left,right) x xyz
#   trajectory_rot6d: [N=100000, T=1000, 2, 6]   (left,right) x first two cols of R
#   T = max_episode_length = ceil(20.0 s / 0.02 s) = 1000  (50 Hz)
#   => ~7.2 GB per file, ~21.6 GB total. Peak host RAM is >= one full dataset
#      on top of the simulator, since batches are accumulated before saving.
#
# USAGE
#   source scripts/source_isaacsim_setup.sh
#   bash tools/regenerate_trajectories.sh
#
# Phase B and the DE dataset boot a 1000-env headless IsaacSim (fixed base
# link, gantry disabled) to run FK. The mime dataset is CPU-only.

set -ex

OUT_DIR=data/trajectories
N_TRAJ=100000
DE_BALANCED="$OUT_DIR/arm_mixed_phaseDE_taskspace_balanced.pt"
mkdir -p "$OUT_DIR"

generate_if_missing() {
  # generate_if_missing <output-path> <command...>
  local dst="$1"; shift
  if [[ -f "$dst" ]]; then
    echo "[skip] $dst already exists"
  else
    "$@"
  fi
}

# ---------------------------------------------------------------------------
# 1. Phase B -- standing + arm trajectory. Narrow joint range (0.3), slow
# waypoints, linear (joint-space) interpolation. The early curriculum dataset.
# Requires the simulator.
# ---------------------------------------------------------------------------
generate_if_missing "$OUT_DIR/arm_smooth_phaseB.pt" \
  python tools/generate_arm_trajectories.py \
    --num-trajectories "$N_TRAJ" \
    --output "$OUT_DIR/arm_smooth_phaseB.pt" \
    --sampling-interval 300 \
    --step-interval 500 \
    --interpolation-method linear \
    --reference-frame base \
    --other-joint-bounds-weight 0.3 \
    --smooth-ratio 0.7

# ---------------------------------------------------------------------------
# 2. Phase DE (balanced) -- walk + arm tracking. Wide joint range (0.7), fast
# waypoint interval, SE(3) task-space interpolation. Requires the simulator.
#
# NOTE: `other_joint_bounds_weight` only widens shoulder_pitch, shoulder_yaw
# and elbow. shoulder_roll and all three wrist joints are pinned to
# `wrist_joint_bounds_weight` (default 0.3) regardless -- see
# ArmTrackingCommand.update_joint_limits. So 0.3 -> 0.7 opens up the three
# proximal joints that dominate reach, not the whole arm uniformly.
# ---------------------------------------------------------------------------
generate_if_missing "$DE_BALANCED" \
  python tools/generate_arm_trajectories.py \
    --num-trajectories "$N_TRAJ" \
    --output "$DE_BALANCED" \
    --sampling-interval 70-400 \
    --step-interval 200-500 \
    --interpolation-method task_space \
    --reference-frame base \
    --other-joint-bounds-weight 0.7 \
    --smooth-ratio 0.7

# ---------------------------------------------------------------------------
# 3. Phase F mime (balanced) -- 3-way mix: 30% FK sampled from the DE dataset
# above, 40% VLA manipulation poses (workspace bounds expanded 20%), 30% mime
# "wall_touch" poses (palm-forward, sampled as axis-angle perturbations to
# avoid the Euler gimbal-lock singularity at pitch = +/-90 deg).
#
# DEPENDS ON STEP 2: --fk-source reads the DE dataset, so it must exist first.
# CPU only -- neither VLA generator boots a simulator.
#
# Every value except --num-trajectories, --output, --sampling-interval and
# --fk-source happens to equal the script default; they are written out
# explicitly so the dataset stays reproducible if those defaults change.
# ---------------------------------------------------------------------------
generate_if_missing "$OUT_DIR/arm_mixed_phaseF_mime_balanced.pt" \
  python tools/generate_vla_trajectories_extension.py \
    --num-trajectories "$N_TRAJ" \
    --output "$OUT_DIR/arm_mixed_phaseF_mime_balanced.pt" \
    --total-steps 1000 \
    --sampling-interval 70-400 \
    --fk-ratio 0.3 \
    --vla-ratio 0.4 \
    --mime-ratio 0.3 \
    --fk-source "$DE_BALANCED" \
    --vla-expand-pct 0.2 \
    --pose-type wall_touch \
    --orientation-noise-deg 20 \
    --smooth-ratio 0.7

echo
echo "Done. Generated datasets:"
ls -lh "$OUT_DIR"
