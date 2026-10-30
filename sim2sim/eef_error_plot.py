#!/usr/bin/env python3
"""Plot EEF tracking error in pelvis frame: position (xyz) and rotation (trace error).

FK computes EEF poses in pelvis frame from the logged joint positions and pelvis pose.
Reference is from logged extras (left/right_eef_command_pos/rot) or defaults:
  left:  pos=[0.15, 0.20, 0.05], R=I
  right: pos=[0.15, -0.20, 0.05], R=I

Rotation error: 0.5 * trace(I - R_d^T @ R)

Usage:
    python eef_error_plot.py                          # auto-picks latest .npz
    python eef_error_plot.py eval_123.npz
    python eef_error_plot.py eval_123.npz --save-dir out/   # save figures instead of showing them

``analyze()`` returns a summary dict (used by sim2sim/analyze.py). pinocchio is
imported lazily: only the pelvis-frame FK fallback needs it.
"""

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

URDF_PATH = Path(__file__).parent.parent / "src/loco_arm_tracking_inference/loco_arm_tracking_inference/urdf/g1_29dof.urdf"


def strip_visuals(urdf_text: str) -> str:
    from defusedxml import ElementTree

    root = ElementTree.fromstring(urdf_text)
    for parent in root.iter():
        for child in list(parent):
            if child.tag.split("}")[-1] in {"visual", "collision"}:
                parent.remove(child)
    xml = ElementTree.tostring(root, encoding="unicode")
    if not xml.lstrip().startswith("<?xml"):
        xml = '<?xml version="1.0"?>\n' + xml
    return xml


def build_pinocchio_model(urdf_path: Path):
    import pinocchio as pin

    with open(urdf_path, "r") as f:
        urdf_text = f.read()
    model = pin.buildModelFromXML(strip_visuals(urdf_text), pin.JointModelFreeFlyer())
    data = model.createData()
    pin_names = [n for n in model.names if n not in ("universe", "root_joint")]
    real2pin = [pin_names.index(n) for n in DOF_NAMES]
    return model, data, real2pin


def compute_fk_in_pelvis(model, data, real2pin, joint_pos_all, pelvis_pos_all, pelvis_orn_xyzw_all):
    """Run FK per sample, return EEF pos (N,3) and rot (N,3,3) in pelvis frame."""
    import pinocchio as pin

    N = len(joint_pos_all)
    pelvis_id = model.getFrameId("pelvis")
    left_id = model.getFrameId("left_wrist_yaw_link")
    right_id = model.getFrameId("right_wrist_yaw_link")

    left_pos = np.zeros((N, 3))
    left_rot = np.zeros((N, 3, 3))
    right_pos = np.zeros((N, 3))
    right_rot = np.zeros((N, 3, 3))

    for i in range(N):
        dof_pin = joint_pos_all[i][real2pin]
        q = np.concatenate([pelvis_pos_all[i], pelvis_orn_xyzw_all[i], dof_pin])
        pin.framesForwardKinematics(model, data, q)

        p_P = data.oMf[pelvis_id].translation
        R_P = data.oMf[pelvis_id].rotation

        p_L = data.oMf[left_id].translation
        R_L = data.oMf[left_id].rotation
        left_pos[i] = R_P.T @ (p_L - p_P)
        left_rot[i] = R_P.T @ R_L

        p_R = data.oMf[right_id].translation
        R_R = data.oMf[right_id].rotation
        right_pos[i] = R_P.T @ (p_R - p_P)
        right_rot[i] = R_P.T @ R_R

    return left_pos, left_rot, right_pos, right_rot


def trace_error(R_d: np.ndarray, R: np.ndarray) -> float:
    """Rotation error: 0.5 * trace(I - R_d^T @ R)."""
    return 0.5 * np.trace(np.eye(3) - R_d.T @ R)


def detect_steady_state(signal, window=50, std_thresh=5.0, min_segment=25):
    """Detect steady-state regions in a 1-D signal (e.g. norm error in mm).

    Uses a rolling standard deviation: when std within *window* samples drops
    below *std_thresh*, the signal is considered settled.  Contiguous settled
    regions shorter than *min_segment* samples are discarded.

    Returns
    -------
    mask : np.ndarray[bool]
        Per-sample boolean mask (True = steady state).
    segments : list[tuple[int, int]]
        List of (start_idx, end_idx) for each steady-state segment.
    """
    N = len(signal)
    mask = np.zeros(N, dtype=bool)
    half = window // 2
    for i in range(N):
        lo = max(0, i - half)
        hi = min(N, i + half + 1)
        if np.std(signal[lo:hi]) < std_thresh:
            mask[i] = True

    # Extract contiguous segments and filter short ones
    segments = []
    start = None
    for i in range(N):
        if mask[i] and start is None:
            start = i
        elif not mask[i] and start is not None:
            if i - start >= min_segment:
                segments.append((start, i))
            else:
                mask[start:i] = False
            start = None
    if start is not None and N - start >= min_segment:
        segments.append((start, N))
    elif start is not None:
        mask[start:N] = False

    return mask, segments


def main():
    args = [a for a in sys.argv[1:] if a != "--save-dir"]
    save_dir = None
    if "--save-dir" in sys.argv:
        save_dir = Path(sys.argv[sys.argv.index("--save-dir") + 1])
        args.remove(str(save_dir))
    # Pick file
    if args:
        npz_path = args[0]
    else:
        files = sorted(glob.glob("*.npz"))
        if not files:
            print("No .npz files found.")
            sys.exit(1)
        npz_path = files[-1]
        print(f"Auto-selected: {npz_path}")
    analyze(npz_path, save_dir)


def analyze(npz_path, save_dir: Path | None = None) -> dict:
    """Run the full analysis; save the figures to save_dir (else show them) and return the summary."""
    summary: dict = {}
    d = np.load(npz_path)
    print(f"Keys: {list(d.keys())}")
    N = len(d["timestamps"])
    print(f"Samples: {N}")
    t = d["timestamps"] - d["timestamps"][0]

    # Build FK — prefer logged reference-frame FK if available, else pelvis-frame FK
    if "ref_fk_left_eef_pos" in d and "ref_fk_right_eef_pos" in d:
        fk_left_pos = d["ref_fk_left_eef_pos"][:N]
        fk_right_pos = d["ref_fk_right_eef_pos"][:N]
        fk_left_rot = d["ref_fk_left_eef_rot"][:N].reshape(N, 3, 3)
        fk_right_rot = d["ref_fk_right_eef_rot"][:N].reshape(N, 3, 3)
        frame_label = "Reference Frame"
        print("Using logged FK data (reference frame)")
    elif "fk_left_eef_pos" in d and "fk_right_eef_pos" in d:
        fk_left_pos = d["fk_left_eef_pos"][:N]
        fk_right_pos = d["fk_right_eef_pos"][:N]
        fk_left_rot = d["fk_left_eef_rot"][:N].reshape(N, 3, 3)
        fk_right_rot = d["fk_right_eef_rot"][:N].reshape(N, 3, 3)
        frame_label = "Pelvis Frame"
        print("Using logged FK data (pelvis frame)")
    else:
        model, pin_data, real2pin = build_pinocchio_model(URDF_PATH)
        fk_left_pos, fk_left_rot, fk_right_pos, fk_right_rot = compute_fk_in_pelvis(
            model, pin_data, real2pin, d["joint_pos"], d["pelvis_pos"], d["pelvis_orn_xyzw"]
        )
        frame_label = "Pelvis Frame"
        print("Using recomputed FK data (pelvis frame)")

    # Reference signals: from extras or defaults
    if "left_eef_command_pos" in d:
        ref_left_pos = d["left_eef_command_pos"]  # (N, 3)
    else:
        ref_left_pos = np.tile([0.15, 0.20, 0.05], (N, 1))

    if "right_eef_command_pos" in d:
        ref_right_pos = d["right_eef_command_pos"]
    else:
        ref_right_pos = np.tile([0.15, -0.20, 0.05], (N, 1))

    if "left_eef_command_rot" in d:
        raw = d["left_eef_command_rot"]
        ref_left_rot = raw.reshape(len(raw), 3, 3)
    else:
        ref_left_rot = np.tile(np.eye(3), (N, 1, 1))

    if "right_eef_command_rot" in d:
        raw = d["right_eef_command_rot"]
        ref_right_rot = raw.reshape(len(raw), 3, 3)
    else:
        ref_right_rot = np.tile(np.eye(3), (N, 1, 1))

    # Truncate all reference signals to N samples (extras may differ slightly)
    ref_left_pos = ref_left_pos[:N]
    ref_right_pos = ref_right_pos[:N]
    ref_left_rot = ref_left_rot[:N]
    ref_right_rot = ref_right_rot[:N]

    # Compute errors
    left_pos_err = fk_left_pos - ref_left_pos  # (N, 3)
    right_pos_err = fk_right_pos - ref_right_pos
    left_rot_err = np.array([trace_error(ref_left_rot[i], fk_left_rot[i]) for i in range(N)])
    right_rot_err = np.array([trace_error(ref_right_rot[i], fk_right_rot[i]) for i in range(N)])

    # Convert trace error to degrees: trace_error = 1 - cos(θ), so θ = arccos(1 - trace_error)
    left_rot_deg = np.degrees(np.arccos(np.clip(1.0 - left_rot_err, -1.0, 1.0)))
    right_rot_deg = np.degrees(np.arccos(np.clip(1.0 - right_rot_err, -1.0, 1.0)))

    # ── Plot: Position error (xyz) ──
    axes_labels = ["x", "y", "z"]
    for side, pos_err in [("Left EEF", left_pos_err), ("Right EEF", right_pos_err)]:
        fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        fig.suptitle(f"{side}: Position Error in {frame_label}")
        for j in range(3):
            axs[j].plot(t, pos_err[:, j] * 1000, alpha=0.8)
            axs[j].set_ylabel(f"e_{axes_labels[j]} (mm)")
            axs[j].grid(True, alpha=0.3)
        axs[-1].set_xlabel("Time (s)")
        fig.tight_layout()

    # ── Plot: Position norm error ──
    left_pos_norm_err = np.linalg.norm(left_pos_err, axis=1) * 1000  # mm
    right_pos_norm_err = np.linalg.norm(right_pos_err, axis=1) * 1000
    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle(f"Position Norm Error (‖e‖₂) in {frame_label}")
    axs[0].plot(t, left_pos_norm_err, alpha=0.8, color="tab:blue")
    axs[0].set_ylabel("Left EEF (mm)")
    axs[0].grid(True, alpha=0.3)
    axs[1].plot(t, right_pos_norm_err, alpha=0.8, color="tab:orange")
    axs[1].set_ylabel("Right EEF (mm)")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True, alpha=0.3)
    fig.tight_layout()

    # ── Steady-state detection & plot ──
    ss_left_mask, ss_left_segs = detect_steady_state(left_pos_norm_err)
    ss_right_mask, ss_right_segs = detect_steady_state(right_pos_norm_err)

    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle("Steady-State Detection — Position Norm Error")
    for ax, norm_err, mask, segs, label, color in [
        (axs[0], left_pos_norm_err, ss_left_mask, ss_left_segs, "Left EEF", "tab:blue"),
        (axs[1], right_pos_norm_err, ss_right_mask, ss_right_segs, "Right EEF", "tab:orange"),
    ]:
        ax.plot(t, norm_err, alpha=0.4, color=color)
        # Shade steady-state regions
        for s, e in segs:
            ax.axvspan(t[s], t[min(e - 1, N - 1)], alpha=0.2, color="green")
            seg_mean = norm_err[s:e].mean()
            seg_std = norm_err[s:e].std()
            mid_t = (t[s] + t[min(e - 1, N - 1)]) / 2
            ax.text(mid_t, seg_mean + 2, f"{seg_mean:.1f}±{seg_std:.1f}", ha="center", fontsize=7, color="darkgreen")
        ax.set_ylabel(f"{label} (mm)")
        ax.grid(True, alpha=0.3)
    axs[-1].set_xlabel("Time (s)")
    fig.tight_layout()

    # Steady-state summary (position + rotation over the same segments).
    # pos: mean of the per-frame L2 position-error norm, and its RMSE.
    # rot: mean of the per-frame geodesic angle, and its RMSE.
    def _rmse(x):
        return np.sqrt(np.mean(np.square(x)))

    if ss_left_segs:
        ss_left_vals = np.concatenate([left_pos_norm_err[s:e] for s, e in ss_left_segs])
        ss_left_rot = np.concatenate([left_rot_deg[s:e] for s, e in ss_left_segs])
        summary["left_steady_state"] = _summary(ss_left_vals, ss_left_rot, len(ss_left_segs))
        print(
            f"Left  SS pos err:  mean‖e‖={ss_left_vals.mean():.1f}mm  "
            f"RMSE={_rmse(ss_left_vals):.1f}mm  "
            f"| rot err: mean={ss_left_rot.mean():.2f}°  RMSE={_rmse(ss_left_rot):.2f}°  "
            f"({len(ss_left_segs)} segments)"
        )
    if ss_right_segs:
        ss_right_vals = np.concatenate([right_pos_norm_err[s:e] for s, e in ss_right_segs])
        ss_right_rot = np.concatenate([right_rot_deg[s:e] for s, e in ss_right_segs])
        summary["right_steady_state"] = _summary(ss_right_vals, ss_right_rot, len(ss_right_segs))
        print(
            f"Right SS pos err:  mean‖e‖={ss_right_vals.mean():.1f}mm  "
            f"RMSE={_rmse(ss_right_vals):.1f}mm  "
            f"| rot err: mean={ss_right_rot.mean():.2f}°  RMSE={_rmse(ss_right_rot):.2f}°  "
            f"({len(ss_right_segs)} segments)"
        )

    # ── Plot: Rotation error in degrees ──
    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle("Rotation Error (degrees)")
    axs[0].plot(t, left_rot_deg, alpha=0.8, color="tab:blue")
    axs[0].set_ylabel("Left EEF (°)")
    axs[0].grid(True, alpha=0.3)
    axs[1].plot(t, right_rot_deg, alpha=0.8, color="tab:orange")
    axs[1].set_ylabel("Right EEF (°)")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True, alpha=0.3)
    fig.tight_layout()

    # ── Plot: Magnified position error (bounded ±25 mm) ──
    for side, pos_err in [("Left EEF", left_pos_err), ("Right EEF", right_pos_err)]:
        fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        fig.suptitle(f"{side}: Position Error (magnified, ±25 mm)")
        for j in range(3):
            axs[j].plot(t, pos_err[:, j] * 1000, alpha=0.8)
            axs[j].set_ylabel(f"e_{axes_labels[j]} (mm)")
            axs[j].set_ylim(-25, 25)
            axs[j].grid(True, alpha=0.3)
        axs[-1].set_xlabel("Time (s)")
        fig.tight_layout()

    # ── Plot: Magnified rotation error (bounded 0 to 10°) ──
    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle("Rotation Error (magnified, 0–10°)")
    axs[0].plot(t, left_rot_deg, alpha=0.8, color="tab:blue")
    axs[0].set_ylabel("Left EEF (°)")
    axs[0].set_ylim(0, 10)
    axs[0].grid(True, alpha=0.3)
    axs[1].plot(t, right_rot_deg, alpha=0.8, color="tab:orange")
    axs[1].set_ylabel("Right EEF (°)")
    axs[1].set_ylim(0, 10)
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True, alpha=0.3)
    fig.tight_layout()

    # ── Plot: Reference vs State – Position (xyz) ──
    colors = ["tab:red", "tab:green", "tab:blue"]
    for side, fk_pos, ref_pos in [("Left EEF", fk_left_pos, ref_left_pos), ("Right EEF", fk_right_pos, ref_right_pos)]:
        fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        fig.suptitle(f"{side}: Reference vs State – Position in {frame_label}")
        for j in range(3):
            axs[j].plot(
                t, ref_pos[:, j] * 1000, linestyle="--", color=colors[j], alpha=0.8, label=f"ref {axes_labels[j]}"
            )
            axs[j].plot(
                t, fk_pos[:, j] * 1000, linestyle="-", color=colors[j], alpha=0.8, label=f"state {axes_labels[j]}"
            )
            axs[j].set_ylabel(f"{axes_labels[j]} (mm)")
            axs[j].legend(loc="upper right")
            axs[j].grid(True, alpha=0.3)
        axs[-1].set_xlabel("Time (s)")
        fig.tight_layout()

    # Overall tracking-error summary (all frames): mean of the per-frame L2
    # position-error norm + its RMSE, and mean geodesic rotation angle + RMSE.
    left_pos_norm_all = np.linalg.norm(left_pos_err, axis=1) * 1000  # mm
    right_pos_norm_all = np.linalg.norm(right_pos_err, axis=1) * 1000
    print(
        f"Left  pos err:  mean‖e‖={left_pos_norm_all.mean():.1f}mm  "
        f"RMSE={_rmse(left_pos_norm_all):.1f}mm  "
        f"| rot err: mean={left_rot_deg.mean():.2f}°  RMSE={_rmse(left_rot_deg):.2f}°"
    )
    print(
        f"Right pos err:  mean‖e‖={right_pos_norm_all.mean():.1f}mm  "
        f"RMSE={_rmse(right_pos_norm_all):.1f}mm  "
        f"| rot err: mean={right_rot_deg.mean():.2f}°  RMSE={_rmse(right_rot_deg):.2f}°"
    )
    summary["left_overall"] = _summary(left_pos_norm_all, left_rot_deg)
    summary["right_overall"] = _summary(right_pos_norm_all, right_rot_deg)

    if save_dir is None:
        plt.show()
    else:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for i, num in enumerate(plt.get_fignums()):
            fig = plt.figure(num)
            title = fig._suptitle.get_text() if fig._suptitle else f"figure {num}"
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60]
            fig.savefig(save_dir / f"{i:02d}_{slug}.png", dpi=80)
        plt.close("all")
    return summary


def _summary(pos_mm: np.ndarray, rot_deg: np.ndarray, segments: int | None = None) -> dict:
    out = {
        "pos_mean_mm": float(pos_mm.mean()),
        "pos_rmse_mm": float(np.sqrt(np.mean(np.square(pos_mm)))),
        "rot_mean_deg": float(rot_deg.mean()),
        "rot_rmse_deg": float(np.sqrt(np.mean(np.square(rot_deg)))),
    }
    if segments is not None:
        out["segments"] = segments
    return out


if __name__ == "__main__":
    main()
