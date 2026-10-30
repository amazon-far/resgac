#!/usr/bin/env python3
"""Analyse one sim-to-sim run folder (``hsmujoco`` env: numpy, matplotlib, cv2).

    python sim2sim/analyze.py sim2sim_runs/<run>

Writes into the run folder:
    summary.json   verdict, reasons, warnings and every metric (for scripts and comparisons)
    report.md      the same, readable
    plots.png      time series with phases shaded
    keyframes.png  still frames at key moments and evenly in between

All streams are aligned on wall-clock time (one host, shared clock).
Run automatically by run.py; can be re-run on an existing folder.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eef_error_plot  # noqa: E402  -- the user's EEF error analysis (steady-state + overall)

MIN_RL_FPS = 45.0
MIN_SIM_RTF = 0.90
WARN_SIM_RTF = 0.97
TRANSIENT_S = 1.0  # skip the first second of each phase for steady-state metrics
MIN_PHASE_SAMPLES = 25  # 0.5 s of 50 Hz truth: shorter recorded slices get no phase row
KEYFRAME_TILES = 16


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_run(run_dir: Path) -> dict:
    run: dict[str, Any] = {"dir": run_dir}
    run["config"] = json.loads((run_dir / "config.json").read_text())
    run["events"] = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    run["truth"] = _load_npz(run_dir / "sim_truth.npz")
    run["commands"] = _load_npz(run_dir / "inference_commands.npz")
    eval_logs = sorted((run_dir / "inference").rglob("eval_*.npz"))
    eval_log = _load_npz(eval_logs[-1]) if eval_logs else None
    run["eval"] = _trim(eval_log) if eval_log is not None else None
    run["eval_path"] = eval_logs[-1] if eval_logs else None
    log = run_dir / "inference.log"
    run["rl_fps"] = (
        [float(x) for x in re.findall(r"RL FPS: ([0-9.]+)", log.read_text(errors="replace"))] if log.exists() else []
    )
    return run


def _load_npz(path: Path) -> dict | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _trim(log: dict) -> dict:
    """Eval-log arrays can differ by one sample (stop lands mid-tick); cut to the shortest."""
    n = min(len(v) for v in log.values() if np.ndim(v) > 0)
    return {k: (v[:n] if np.ndim(v) > 0 else v) for k, v in log.items()}


def last_error_line(log_path: Path) -> str | None:
    """Last loguru ERROR line, else the last line of the last traceback, trimmed."""
    if not log_path.exists():
        return None
    lines = log_path.read_text(errors="replace").splitlines()
    errors = [line.split(" - ", 1)[-1] for line in lines if "| ERROR" in line]
    if errors:
        return errors[-1][:300]
    tracebacks = [i for i, line in enumerate(lines) if line.startswith("Traceback")]
    if tracebacks:
        tail = [line for line in lines[tracebacks[-1] :] if line and not line.startswith(" ")]
        return tail[-1][:300] if tail else None
    return None


def first_event(events, name, src=None, **match):
    for e in events:
        if e["event"] == name and (src is None or e["src"] == src) and all(e.get(k) == v for k, v in match.items()):
            return e
    return None


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------


def quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (q_wxyz[..., i] for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def yaw_of(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (q_wxyz[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_deg(q_wxyz: np.ndarray) -> np.ndarray:
    x, y = q_wxyz[..., 1], q_wxyz[..., 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def rot_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Angle of R_a^T R_b for flattened (N, 9) row-major rotation matrices."""
    a, b = rot_a.reshape(-1, 3, 3), rot_b.reshape(-1, 3, 3)
    trace = np.einsum("nji,nji->n", a, b)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


def phases(run) -> list[dict]:
    labels = [e for e in run["events"] if e["src"] == "orchestrator" and e["event"] == "phase"]
    end = run["events"][-1]["t"]
    return [
        {"label": e["label"], "t0": e["t"], "t1": labels[i + 1]["t"] if i + 1 < len(labels) else end}
        for i, e in enumerate(labels)
    ]


def truth_signals(run) -> dict:
    tr = run["truth"]
    yaw = yaw_of(tr["pelvis_quat_wxyz"])
    c, s = np.cos(yaw), np.sin(yaw)
    v = tr["pelvis_lin_vel_world"]
    rot = quat_to_rotmat(tr["pelvis_quat_wxyz"])
    ang_world = np.einsum("nij,nj->ni", rot, tr["pelvis_ang_vel_body"])
    return {
        "t": tr["t_wall"],
        "z": tr["pelvis_pos"][:, 2],
        "xy": tr["pelvis_pos"][:, :2],
        "tilt": tilt_deg(tr["pelvis_quat_wxyz"]),
        "yaw": np.unwrap(yaw),
        "vx": c * v[:, 0] + s * v[:, 1],  # heading frame
        "vy": -s * v[:, 0] + c * v[:, 1],
        "wz": ang_world[:, 2],
        "grf": tr["foot_grf_z"],
        "band": tr["gantry_xfrc"][:, 2],
        "push": np.linalg.norm(tr["push_force_left"], axis=1) + np.linalg.norm(tr["push_force_right"], axis=1),
    }


def command_at(run, key: str, t: np.ndarray) -> np.ndarray | None:
    cmd = run["commands"]
    if cmd is None or key not in cmd:
        return None
    # Zero-order hold: the command in force at each time.
    idx = np.clip(np.searchsorted(cmd["t_wall"], t, side="right") - 1, 0, len(cmd["t_wall"]) - 1)
    return cmd[key][idx]


def ee_errors(run) -> dict | None:
    ev = run["eval"]
    if ev is None or "ref_fk_left_eef_pos" not in ev:
        return None
    out = {"t": ev["timestamps"]}
    for side in ("left", "right"):
        out[f"{side}_pos_mm"] = 1000 * np.linalg.norm(
            ev[f"ref_fk_{side}_eef_pos"] - ev[f"{side}_eef_command_pos"], axis=1
        )
        out[f"{side}_rot_deg"] = rot_angle_deg(ev[f"{side}_eef_command_rot"], ev[f"ref_fk_{side}_eef_rot"])
    if "pelvis_z_legfk" in ev and np.any(ev["pelvis_z_legfk"] != 0):
        out["legfk_z"] = ev["pelvis_z_legfk"]
    return out


LIFTOFF_GRF_N = 15.0  # a foot carrying less than this is in the air
STEP_MIN_POS_M = 0.02  # a command jump above this (or STEP_MIN_ROT_DEG) starts a step
STEP_MIN_ROT_DEG = 3.0
STEP_SETTLE_BAND_M = 0.01
STEP_STEADY_S = 0.5  # steady-state error = mean over the last 0.5 s before the next step


def step_response(run) -> dict | None:
    """Per-hand step-response statistics when the reference is a sequence of pose steps.

    Steps are detected as jumps in the commanded EE pose (eval log, reference
    frame). For each step: rise time (error down to 10 % of the step size),
    settling time (error stays within 1 cm), overshoot past the target along the
    step direction (% of step size) and steady-state error (last 0.5 s before the
    next step); rotation gets rise time and steady-state angle.
    """
    ev = run["eval"]
    if ev is None or "ref_fk_left_eef_pos" not in ev:
        return None
    t = ev["timestamps"]
    out: dict = {}
    for side in ("left", "right"):
        cmd_p, fk_p = ev[f"{side}_eef_command_pos"], ev[f"ref_fk_{side}_eef_pos"]
        cmd_r, fk_r = ev[f"{side}_eef_command_rot"], ev[f"ref_fk_{side}_eef_rot"]
        jump_p = np.linalg.norm(np.diff(cmd_p, axis=0), axis=1)
        jump_r = rot_angle_deg(cmd_r[:-1], cmd_r[1:])
        starts = np.where((jump_p > STEP_MIN_POS_M) | (jump_r > STEP_MIN_ROT_DEG))[0] + 1
        if len(starts) < 3:
            return None
        ends = [*starts[1:], len(t)]
        err_p = np.linalg.norm(fk_p - cmd_p, axis=1)
        err_r = rot_angle_deg(cmd_r, fk_r)
        steps = []
        for s, e in zip(starts, ends):
            if e - s < 10:
                continue
            tt = t[s:e] - t[s]
            size_p = float(np.linalg.norm(cmd_p[s] - cmd_p[s - 1]))
            size_r = float(rot_angle_deg(cmd_r[s - 1 : s], cmd_r[s : s + 1])[0])
            steady = tt >= tt[-1] - STEP_STEADY_S
            row: dict[str, float | None] = {
                "size_m": size_p,
                "size_deg": size_r,
                "steady_mm": float(1000 * err_p[s:e][steady].mean()),
                "steady_deg": float(err_r[s:e][steady].mean()),
            }
            if size_p > STEP_MIN_POS_M:
                within = np.where(err_p[s:e] <= 0.1 * size_p)[0]
                row["rise_s"] = float(tt[within[0]]) if len(within) else None
                outside = np.where(err_p[s:e] > STEP_SETTLE_BAND_M)[0]
                row["settle_s"] = (
                    float(tt[outside[-1]])
                    if len(outside) and outside[-1] < len(tt) - 1
                    else (0.0 if not len(outside) else None)
                )
                direction = (cmd_p[s] - cmd_p[s - 1]) / size_p
                past = (fk_p[s:e] - cmd_p[s:e]) @ direction
                row["overshoot_pct"] = float(100 * max(0.0, past.max()) / size_p)
            if size_r > STEP_MIN_ROT_DEG:
                within = np.where(err_r[s:e] <= 0.1 * size_r)[0]
                row["rot_rise_s"] = float(tt[within[0]]) if len(within) else None
            steps.append(row)

        def agg(key):
            vals = [r[key] for r in steps if r.get(key) is not None]
            missing = sum(1 for r in steps if key in r and r[key] is None)
            if not vals:
                return None
            return {"median": float(np.median(vals)), "max": float(np.max(vals)), "never_reached": missing}

        out[side] = {
            "n_steps": len(steps),
            **{k: agg(k) for k in ("rise_s", "settle_s", "overshoot_pct", "steady_mm", "rot_rise_s", "steady_deg")},
        }
    return out


def _direction_label(force) -> str:
    f = np.asarray(force, dtype=float)
    axis = int(np.argmax(np.abs(f)))
    if axis == 2:
        return "down" if f[2] < 0 else "up"
    return ("+" if f[axis] > 0 else "-") + "xy"[axis]


def force_analysis(run, sig, ee) -> dict | None:
    """Metrics inside each wrist-push window and pushed-vs-calm averages over the task."""
    events = run["events"]
    starts = [e for e in events if e["event"] == "push_started" and e["src"] == "sim" and e.get("body") == "left"]
    if not starts or sig is None:
        return None
    ends = [e for e in events if e["event"] == "push_ended" and e["src"] == "sim" and e.get("body") == "left"]
    task_start = first_event(events, "key", src="inference", key="m")
    stopped = first_event(events, "stopped", src="inference")
    t_task0 = task_start["t"] if task_start else sig["t"][0]
    t_task1 = stopped["t"] if stopped else sig["t"][-1]

    def tracking(sel_truth, sel_ee) -> dict:
        out: dict = {}
        if ee is not None and sel_ee.any():
            out["ee_left_mm"] = float(ee["left_pos_mm"][sel_ee].mean())
            out["ee_right_mm"] = float(ee["right_pos_mm"][sel_ee].mean())
        for axis in ("vx", "vy", "wz"):
            cmd = command_at(run, axis, sig["t"][sel_truth])
            if cmd is not None and sel_truth.any():
                out[f"{axis}_rmse"] = rmse(sig[axis][sel_truth], cmd)
        return out

    windows = []
    on_truth = np.zeros_like(sig["t"], dtype=bool)
    on_ee = np.zeros_like(ee["t"], dtype=bool) if ee is not None else None
    for i, start in enumerate(starts):
        t0 = start["t"]
        t1 = ends[i]["t"] if i < len(ends) else t0 + float(start["duration"])
        sel = (sig["t"] >= t0) & (sig["t"] < t1)
        sel_ee = (ee["t"] >= t0) & (ee["t"] < t1) if ee is not None else None
        on_truth |= sel
        if on_ee is not None:
            on_ee |= sel_ee
        if sel.sum() < 2:
            continue
        grf = sig["grf"][sel]
        swing = grf < LIFTOFF_GRF_N
        liftoffs = int(np.sum(swing[1:] & ~swing[:-1]))  # per foot, summed: a step lifts one foot
        window = {
            "direction": _direction_label(start["force"]),
            "foot_liftoffs": liftoffs,
            "force_N": start["force"],
            "t_from_task_start_s": t0 - t_task0,
            "pelvis_travel_m": float(np.linalg.norm(sig["xy"][sel][-1] - sig["xy"][sel][0])),
            "yaw_change_deg": float(np.degrees(sig["yaw"][sel][-1] - sig["yaw"][sel][0])),
            "tilt_max_deg": float(sig["tilt"][sel].max()),
            **tracking(sel, sel_ee if sel_ee is not None else np.zeros(0, dtype=bool)),
        }
        windows.append(window)
    task = (sig["t"] >= t_task0) & (sig["t"] < t_task1)
    pushed_ee = calm_ee = np.zeros(0, dtype=bool)
    if ee is not None and on_ee is not None:
        task_ee = (ee["t"] >= t_task0) & (ee["t"] < t_task1)
        pushed_ee, calm_ee = task_ee & on_ee, task_ee & ~on_ee
    return {
        "windows": windows,
        "pushed": tracking(task & on_truth, pushed_ee),
        "calm": tracking(task & ~on_truth, calm_ee),
    }


def stats(x: np.ndarray) -> dict | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {"mean": float(np.mean(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def rmse(a, b) -> float | None:
    if a is None or b is None or len(a) == 0:
        return None
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def phase_metrics(run, sig, ee, phase) -> dict | None:
    t = sig["t"]
    full = (t >= phase["t0"]) & (t < phase["t1"])
    steady = (t >= phase["t0"] + TRANSIENT_S) & (t < phase["t1"])
    m = {"label": phase["label"], "duration_s": phase["t1"] - phase["t0"]}
    if full.sum() < MIN_PHASE_SAMPLES:
        return None  # (almost) nothing recorded in this phase, e.g. before the recording start
    m["pelvis_z_mean_m"] = float(np.mean(sig["z"][full]))
    m["tilt_max_deg"] = float(np.max(sig["tilt"][full]))
    m["xy_travel_m"] = float(np.linalg.norm(sig["xy"][full][-1] - sig["xy"][full][0]))
    m["yaw_change_deg"] = float(np.degrees(sig["yaw"][full][-1] - sig["yaw"][full][0]))
    if steady.sum() >= 2:
        for axis in ("vx", "vy", "wz"):
            commanded = command_at(run, axis, t[steady])
            if commanded is not None:
                m[f"{axis}_cmd"] = float(np.mean(commanded))
                m[f"{axis}_actual"] = float(np.mean(sig[axis][steady]))
                m[f"{axis}_rmse"] = rmse(sig[axis][steady], commanded)
    if ee is not None:
        sel = (ee["t"] >= phase["t0"]) & (ee["t"] < phase["t1"])
        if sel.any():
            for side in ("left", "right"):
                m[f"ee_{side}_pos_mm"] = stats(ee[f"{side}_pos_mm"][sel])
                m[f"ee_{side}_rot_deg"] = stats(ee[f"{side}_rot_deg"][sel])
    return m


def summarize(run) -> dict:
    events = run["events"]
    cfg = run["config"]
    sig = truth_signals(run) if run["truth"] is not None else None
    ee = ee_errors(run)
    reasons, warnings = [], []

    run_end = first_event(events, "run_end", src="orchestrator") or {}
    if run_end.get("failure"):
        reasons.append(f"run aborted: {run_end['failure']}")
        for name in ("inference", "sim"):
            error = last_error_line(run["dir"] / f"{name}.log")
            if error:
                reasons.append(f"{name}.log: {error}")
    fall = first_event(events, "fall", src="sim")
    policy_on = first_event(events, "key", src="inference", key="]")
    released = first_event(events, "gantry_released", src="sim")
    if fall:
        after = f" {fall['t'] - policy_on['t']:.1f} s after policy start" if policy_on else ""
        reasons.append(f"fell{after} (pelvis z {fall['pelvis_z']:.2f} m, tilt {fall['tilt_deg']:.0f} deg)")
    if released is None:
        reasons.append("gantry was never released")

    rtf = [e["rtf"] for e in events if e["event"] == "status" and e["src"] == "sim"][1:]
    rtf_stats = {"mean": float(np.mean(rtf)), "min": float(np.min(rtf))} if rtf else None
    if rtf_stats and rtf_stats["mean"] < MIN_SIM_RTF:
        reasons.append(f"sim ran at {rtf_stats['mean']:.2f}x real time (< {MIN_SIM_RTF})")
    elif rtf_stats and rtf_stats["min"] < WARN_SIM_RTF:
        warnings.append(f"sim real-time factor dipped to {rtf_stats['min']:.2f}")

    fps = run["rl_fps"][1:]  # first report covers start-up
    fps_stats = {"mean": float(np.mean(fps)), "min": float(np.min(fps))} if fps else None
    if fps_stats and fps_stats["min"] < MIN_RL_FPS:
        reasons.append(f"policy loop dropped to {fps_stats['min']:.1f} Hz (< {MIN_RL_FPS})")
    recording = first_event(events, "recording_started", src="sim")
    if recording is None:
        warnings.append(
            "recording never started (run ended before the robot was on the policy and stable); see setup.mp4"
        )
    elif not recording["stable"]:
        warnings.append(
            f"robot not stable when recording started (speed {recording['pelvis_speed']:.2f} m/s, "
            f"tilt {recording['tilt_deg']:.1f} deg after waiting {recording['waited_s']:.1f} s)"
        )
    if run["eval"] is None:
        reasons.append("no eval log saved")

    stale = None
    if sig is not None and released is not None:
        after_release = sig["t"] > released["t"] + 0.05
        stale = float(np.max(np.abs(sig["band"][after_release]))) if after_release.any() else None
        if stale and stale > 1e-6:
            reasons.append(f"gantry force still applied after release ({stale:.1f} N)")

    phase_list = phases(run)
    stopped = first_event(events, "stopped", src="inference")
    active = [
        p for p in phase_list
        if policy_on and p["t1"] > policy_on["t"] and (stopped is None or p["t0"] < stopped["t"])
    ]  # fmt: skip
    per_phase = [m for p in active if (m := phase_metrics(run, sig, ee, p)) is not None] if sig is not None else []

    overall_ee = None
    if ee is not None:
        overall_ee = {
            f"{side}_{kind}": stats(ee[f"{side}_{kind}"])
            for side in ("left", "right")
            for kind in ("pos_mm", "rot_deg")
        }
    height_est = None
    if ee is not None and "legfk_z" in ee and sig is not None:
        true_z = np.interp(ee["t"], sig["t"], sig["z"])
        height_est = stats(np.abs(ee["legfk_z"] - true_z) * 1000)

    policy_ready = first_event(events, "policy_ready", src="inference") or {}
    return {
        "verdict": "FAIL" if reasons else "PASS",
        "reasons": reasons,
        "warnings": warnings,
        "scenario": cfg["scenario"]["name"],
        "model": cfg["files"]["model"],
        "model_sha256": cfg["files"]["model_sha256"],
        "motion": cfg["files"]["motion"],
        "policy_class": policy_ready.get("policy_class"),
        "is_sim": cfg.get("is_sim"),
        "code": cfg["code"],
        "fell": fall is not None,
        "recording": {
            "started_after_policy_start_s": (recording["t"] - policy_on["t"]) if recording and policy_on else None,
            "robot_stable": recording["stable"] if recording else None,
        },
        "fall_after_policy_start_s": (fall["t"] - policy_on["t"]) if fall and policy_on else None,
        "sim_real_time_factor": rtf_stats,
        "policy_rate_hz": fps_stats,
        "gantry": {
            "band_force_at_release_N": released.get("band_force_at_release") if released else None,
            "max_force_after_release_N": stale,
        },
        "ee_error": overall_ee,
        "step_response": step_response(run),
        "force": force_analysis(run, sig, ee),
        "eef_error_plot": eef_error_plot.analyze(run["eval_path"], run["dir"] / "eef_error")
        if run["eval_path"]
        else None,
        "legfk_height_error_mm": height_est,
        "phases": per_phase,
        "files": {
            "video": "video.mp4",
            "eval_log": str(run["eval_path"].relative_to(run["dir"])) if run["eval_path"] else None,
            "sim_truth": "sim_truth.npz",
            "events": "events.jsonl",
        },
    }


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------


def plot(run, summary, out: Path) -> None:
    sig = truth_signals(run)
    ee = ee_errors(run)
    t0 = (first_event(run["events"], "recording_started", src="sim") or run["events"][0])["t"]
    t = sig["t"] - t0
    fig, axes = plt.subplots(6, 1, figsize=(14, 16), sharex=True)

    ax = axes[0]
    ax.plot(t, sig["z"], label="pelvis z (sim truth)")
    if ee is not None and "legfk_z" in ee:
        ax.plot(ee["t"] - t0, ee["legfk_z"], label="pelvis z (inference leg-FK estimate)", alpha=0.8)
    ax.set_ylabel("height [m]")

    ax = axes[1]
    ax.plot(t, sig["tilt"], color="tab:red", label="pelvis tilt")
    ax.set_ylabel("tilt [deg]")

    for ax, (axis, unit) in zip(axes[2:4], (("vx", "m/s"), ("vy", "m/s"))):
        ax.plot(t, sig[axis], label=f"{axis} actual (heading frame)")
        commanded = command_at(run, axis, sig["t"])
        if commanded is not None:
            ax.step(t, commanded, where="post", label=f"{axis} command", color="k", lw=1)
        ax.set_ylabel(f"{axis} [{unit}]")
    commanded = command_at(run, "wz", sig["t"])
    axes[3].plot(t, sig["wz"], label="wz actual", color="tab:green", alpha=0.7)
    if commanded is not None:
        axes[3].step(t, commanded, where="post", label="wz command", color="tab:green", lw=1, ls="--")
    axes[3].set_ylabel("vy [m/s] / wz [rad/s]")

    ax = axes[4]
    if ee is not None:
        for side in ("left", "right"):
            ax.plot(ee["t"] - t0, ee[f"{side}_pos_mm"], label=f"{side} EE position error")
    ax.set_ylabel("EE error [mm]")

    ax = axes[5]
    ax.plot(t, sig["grf"][:, 0], label="left foot GRF z")
    ax.plot(t, sig["grf"][:, 1], label="right foot GRF z")
    ax.plot(t, sig["band"], label="gantry force z", color="gray")
    ax.plot(t, sig["push"], label="wrist push |F| (sum)", color="tab:purple")
    ax.set_ylabel("force [N]")
    ax.set_xlabel("time since recording start [s]")

    for i, phase in enumerate(phases(run)):
        for ax in axes:
            if i % 2:
                ax.axvspan(phase["t0"] - t0, phase["t1"] - t0, color="0.92", zorder=0)
        axes[0].annotate(
            phase["label"], (phase["t0"] - t0, 1.02), xycoords=("data", "axes fraction"), fontsize=7, rotation=30
        )
    for name, src, color in (
        ("gantry_released", "sim", "tab:gray"),
        ("fall", "sim", "tab:red"),
        ("stopped", "inference", "k"),
    ):
        e = first_event(run["events"], name, src=src)
        if e:
            for ax in axes:
                ax.axvline(e["t"] - t0, color=color, ls="--", lw=1)
    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", fontsize=8)
    title = f"{summary['scenario']} | {Path(summary['model']).name} | {summary['verdict']}"
    if summary["reasons"]:
        title += ": " + "; ".join(summary["reasons"])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def keyframes(run, out: Path) -> None:
    frames = sorted((run["dir"] / "frames").glob("t*.jpg"))
    if not frames or run["truth"] is None:
        return
    sim_t = np.array([float(f.stem[1:]) for f in frames])
    tr = run["truth"]
    wall = np.interp(sim_t, tr["t_sim"], tr["t_wall"])
    pick_set = set(np.linspace(0, len(frames) - 1, KEYFRAME_TILES - 4).round().astype(int))
    for name, src, extra in (
        ("gantry_released", "sim", {}),
        ("key", "inference", {"key": "]"}),
        ("fall", "sim", {}),
        ("stopped", "inference", {}),
    ):
        e = first_event(run["events"], name, src=src, **extra)
        if e and e["t"] >= wall[0]:  # frames exist only from the recording start
            pick_set.add(int(np.clip(np.searchsorted(wall, e["t"] + 0.5), 0, len(frames) - 1)))
    picks = sorted(pick_set)[:KEYFRAME_TILES]
    labels = {p["label"]: p for p in phases(run)}
    tiles = []
    for i in picks:
        img = cv2.imread(str(frames[i]))
        phase = next((lab for lab, p in labels.items() if p["t0"] <= wall[i] < p["t1"]), "")
        cv2.rectangle(img, (0, img.shape[0] - 22), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(
            img,
            f"sim t={sim_t[i]:.0f}s  {phase}",
            (6, img.shape[0] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(img)
    cols = max(1, round(2000 / tiles[0].shape[1]))  # sheets about 2000 px wide, whatever the still size
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(f"{v:.1f}" for v in value) + "]"
    if isinstance(value, dict):
        return " / ".join(f"{_fmt(value.get(k), 1)}" for k in ("mean", "p95", "max"))
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(summary: dict, out: Path) -> None:
    s = summary
    code = s["code"]
    lines = [
        f"# sim2sim: {s['scenario']} - **{s['verdict']}**",
        "",
        f"- Model: `{s['model']}` (sha256 `{s['model_sha256'][:12]}`)",
        f"- Motion: `{s['motion']}`",
        f"- Policy class: `{s['policy_class']}`, is_sim={s['is_sim']}",
        *(
            f"- {name}: `{info['commit'][:10] if info and info.get('commit') else '?'}` "
            f"({info.get('branch') if info else '?'}, {info.get('dirty_files', '?') if info else '?'} dirty files) {info.get('repo', '') if info else ''}"
            for name, info in code.items()
        ),
        "",
    ]
    if s["reasons"]:
        lines += ["**Failed because:**", *[f"- {r}" for r in s["reasons"]], ""]
    if s["warnings"]:
        lines += ["**Warnings:**", *[f"- {w}" for w in s["warnings"]], ""]
    rtf, fps = s["sim_real_time_factor"] or {}, s["policy_rate_hz"] or {}
    gantry = s["gantry"]
    lines += [
        "| | |",
        "|---|---|",
        f"| Fell | {s['fell']}"
        + (
            f" ({s['fall_after_policy_start_s']:.1f} s after policy start)"
            if s["fell"] and s["fall_after_policy_start_s"]
            else ""
        )
        + " |",
        f"| Recording started | {_fmt(s['recording']['started_after_policy_start_s'], 1)} s after policy start, "
        f"robot stable: {s['recording']['robot_stable']} |",
        f"| Sim real-time factor (mean / min) | {_fmt(rtf.get('mean'), 2)} / {_fmt(rtf.get('min'), 2)} |",
        f"| Policy loop rate (mean / min) | {_fmt(fps.get('mean'), 1)} / {_fmt(fps.get('min'), 1)} Hz |",
        f"| Gantry band force at release (cleared) | {_fmt(gantry['band_force_at_release_N'])} N |",
        f"| Leg-FK height estimate error (mean / p95 / max) | {_fmt(s['legfk_height_error_mm'])} mm |",
    ]
    if s["ee_error"]:
        for key, value in s["ee_error"].items():
            unit = "mm" if key.endswith("mm") else "deg"
            lines.append(
                f"| EE {key.rsplit('_', 2)[0]} {'position' if unit == 'mm' else 'rotation'} error (mean / p95 / max) | {_fmt(value)} {unit} |"
            )
    if s.get("force"):
        f = s["force"]
        lines += [
            "",
            "## Under wrist pushes (world frame, both wrists)",
            "",
            "| | EE L mm | EE R mm | vx RMSE | vy RMSE | wz RMSE |",
            "|---|---|---|---|---|---|",
        ]
        for name in ("pushed", "calm"):
            m = f[name]
            lines.append(
                f"| task, {name} | {_fmt(m.get('ee_left_mm'), 1)} | {_fmt(m.get('ee_right_mm'), 1)} "
                f"| {_fmt(m.get('vx_rmse'), 3)} | {_fmt(m.get('vy_rmse'), 3)} | {_fmt(m.get('wz_rmse'), 3)} |"
            )
        lines += [
            "",
            "| push | starts s | travel m | yaw deg | max tilt | foot lift-offs | EE L mm | EE R mm | vx / vy / wz RMSE |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for w in f["windows"]:
            lines.append(
                f"| {w['direction']} {np.linalg.norm(w['force_N']):.0f} N | {w['t_from_task_start_s']:.1f} "
                f"| {w['pelvis_travel_m']:.2f} | {w['yaw_change_deg']:+.1f} | {w['tilt_max_deg']:.1f} | {w['foot_liftoffs']} "
                f"| {_fmt(w.get('ee_left_mm'), 1)} | {_fmt(w.get('ee_right_mm'), 1)} "
                f"| {_fmt(w.get('vx_rmse'), 2)} / {_fmt(w.get('vy_rmse'), 2)} / {_fmt(w.get('wz_rmse'), 2)} |"
            )
    if s.get("eef_error_plot"):
        lines += [
            "",
            "## EEF error (eef_error_plot.py; figures in `eef_error/`)",
            "",
            "| Hand | overall pos mean / RMSE mm | overall rot mean / RMSE deg | steady-state pos mean / RMSE mm | steady-state rot mean / RMSE deg | SS segments |",
            "|---|---|---|---|---|---|",
        ]
        for side in ("left", "right"):
            o, ss = s["eef_error_plot"].get(f"{side}_overall"), s["eef_error_plot"].get(f"{side}_steady_state")
            if not o:
                continue
            ss_cells = (
                f"{ss['pos_mean_mm']:.1f} / {ss['pos_rmse_mm']:.1f} | {ss['rot_mean_deg']:.2f} / {ss['rot_rmse_deg']:.2f} | {ss['segments']}"
                if ss
                else "- | - | 0"
            )
            lines.append(
                f"| {side} | {o['pos_mean_mm']:.1f} / {o['pos_rmse_mm']:.1f} | {o['rot_mean_deg']:.2f} / {o['rot_rmse_deg']:.2f} | {ss_cells} |"
            )
    if s.get("step_response"):
        lines += [
            "",
            "## Step response (per step: median / max; `never` = steps where it was never reached)",
            "",
            "| Hand | steps | rise time s (90 %) | settling s (1 cm) | overshoot % | steady-state mm | rot rise s | rot steady deg |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for side, r in s["step_response"].items():

            def mm(key, digits=2):
                v = r.get(key)
                if not v:
                    return "-"
                tail = f" (never {v['never_reached']})" if v["never_reached"] else ""
                return f"{v['median']:.{digits}f} / {v['max']:.{digits}f}{tail}"

            lines.append(
                f"| {side} | {r['n_steps']} | {mm('rise_s')} | {mm('settle_s')} | {mm('overshoot_pct', 1)} "
                f"| {mm('steady_mm', 1)} | {mm('rot_rise_s')} | {mm('steady_deg', 1)} |"
            )
    lines += [
        "",
        "## Phases (after policy start; velocity metrics skip each phase's first second)",
        "",
        "| Phase | s | pelvis z | max tilt | travel | yaw change deg | vx cmd/act | vy cmd/act | wz cmd/act | EE L pos mm (mean/p95/max) | EE R pos mm |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in s["phases"]:

        def ca(axis):
            return (
                f"{_fmt(p.get(axis + '_cmd'), 2)} / {_fmt(p.get(axis + '_actual'), 2)}" if axis + "_cmd" in p else "-"
            )

        lines.append(
            f"| {p['label']} | {p['duration_s']:.1f} | {_fmt(p.get('pelvis_z_mean_m'), 3)} | {_fmt(p.get('tilt_max_deg'), 1)} "
            f"| {_fmt(p.get('xy_travel_m'), 2)} | {_fmt(p.get('yaw_change_deg'), 1)} | {ca('vx')} | {ca('vy')} | {ca('wz')} "
            f"| {_fmt(p.get('ee_left_pos_mm'))} | {_fmt(p.get('ee_right_pos_mm'))} |"
        )
    lines += [
        "",
        "## Files",
        "",
        "- `video.mp4` - from the recording start (policy on, robot stable): tracking camera with time, phase, pelvis state and push overlay",
        "- `setup.mp4` - half resolution, sim start until the recording start (gantry, stiff hold, policy start)",
        "- `plots.png`, `keyframes.png` - time series and stills",
        f"- `{s['files']['eval_log']}` - inference eval log (`EvalLogger` format)",
        "- `sim_truth.npz` - 50 Hz ground truth from MuJoCo, from the recording start (pelvis pose/velocity, joints, torques, foot forces, wrist poses, gantry and push forces)",
        "- `inference_commands.npz` - 20 Hz policy state from the recording start (policy on, motion index, vx/vy/wz/height commands)",
        "- `events.jsonl` - merged timeline of all three processes; `sim.log`, `inference.log` - raw process output",
        "- `config.json` - exact commands, model hash and commits",
    ]
    out.write_text("\n".join(lines) + "\n")


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    run = load_run(run_dir)
    summary = summarize(run)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    report(summary, run_dir / "report.md")
    if run["truth"] is not None:
        plot(run, summary, run_dir / "plots.png")
        keyframes(run, run_dir / "keyframes.png")
    print(f"{summary['verdict']}: {run_dir}")
    for reason in summary["reasons"]:
        print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
