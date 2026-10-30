"""MuJoCo side of the automated sim-to-sim test (runs in the ``hsmujoco`` env).

``MuJoCo`` below is the stock holosoma MuJoCo simulator with three additions,
all driven from ``SimHarness`` hooks around the stock physics step:

- an automated operator for the virtual gantry: lower it in the same 0.1 m
  steps as viewer key ``8`` until the feet carry the robot, then release it
  through the same command as key ``9``;
- fixed wrist pushes on command;
- recording, from the moment the policy is on and the robot is stable: H.264
  video with a status overlay, 1 Hz still frames and a 50 Hz ground-truth log
  (before that, a half-resolution setup.mp4); fall detection from release on.

The class must be named ``MuJoCo`` so holosoma's simulator-type detection
accepts it (same convention as ``holosoma.simulator.mujoco.button_task``).
"""

from __future__ import annotations

import os
import queue
import threading
from typing import Any
import shutil
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np
from holosoma.simulator.mujoco.mujoco import MuJoCo as _StockMuJoCo
from holosoma.simulator.shared.virtual_gantry import GantryCommand, GantryCommandData
from loguru import logger

from protocol import EventLog

GRAVITY = 9.81

# Gantry deploy procedure (fixed so every run deploys the robot identically).
DEPLOY_WAIT_FOR_LOWCMD_S = 0.5  # stiff-hold commands must be arriving this long first
DEPLOY_LOWER_STEP_M = 0.1  # same as viewer key 8
DEPLOY_LOWER_PERIOD_S = 0.25  # one "key press" every 0.25 s
# "Feet loaded": the band carries at most half the weight and the feet at least
# 40 %, continuously for DEPLOY_LOADED_FOR_S (rejects the landing bounce, when
# the feet briefly see a large impact force while the band still holds the robot).
DEPLOY_MAX_BAND_FRACTION = 0.5
DEPLOY_MIN_FEET_FRACTION = 0.4
DEPLOY_LOADED_FOR_S = 0.5
DEPLOY_HOLD_S = 1.0  # settle on the feet before releasing
DEPLOY_MAX_LOWERINGS = 40

# Fall detection, active after the gantry is released.
FALL_PELVIS_Z_M = 0.45
FALL_TILT_DEG = 55.0

TRUTH_RATE_HZ = 50.0
STILL_FRAME_PERIOD_S = 1.0
STATUS_PERIOD_S = 1.0
TRUTH_CHECKPOINT_PERIOD_S = 10.0
CAMERA_DISTANCE_M = 2.2  # both views; the robot fills ~3/4 of a portrait frame's height
CAMERA_LOOKAT_DZ = -0.1  # m below the pelvis: the robot's vertical middle

# Recording (video.mp4, stills, sim_truth.npz) starts on the orchestrator's
# "record" command, issued once the policy is on, as soon as the robot is stable
# on its feet: pelvis horizontal speed and tilt below these limits for
# RECORD_STABLE_FOR_S. After RECORD_MAX_WAIT_S it starts anyway and says so.
# Until then frames go to a half-resolution setup.mp4 (gantry, stiff hold,
# policy start) for diagnosing runs that fail before recording.
RECORD_MAX_SPEED_M_S = 0.05
RECORD_MAX_TILT_DEG = 10.0
RECORD_STABLE_FOR_S = 0.5
RECORD_MAX_WAIT_S = 5.0


class SimHarness:
    """Operator, recorder and ground-truth logger for one sim-to-sim run."""

    def __init__(self, run_dir: Path, video_fps: int, width: int, height: int):
        self.run_dir = run_dir
        self.events = EventLog(run_dir / "events_sim.jsonl", "sim")
        self.commands: queue.Queue[dict] = queue.Queue()
        self.video_fps = video_fps
        self.width = width
        self.height = height
        self.frames_dir = run_dir / "frames"
        self.frames_dir.mkdir(exist_ok=True)

        self.sim: Any = None  # the stock MuJoCo simulator, set on the first physics step
        self.label = "starting"
        self.quit_requested = False
        self._deploy: Any = None  # deploy state machine (dict) while lowering the gantry
        self._released = False
        self._fallen = False
        self._pushes: list[dict] = []
        self._schedule: Any = None  # repeating force schedule (dict) once started
        self._truth: dict[str, list] = {}
        self.recording = False
        self._record_request: Any = None  # pending "record" command (dict) until the robot is stable
        self._step = 0
        self._wall_start: float | None = None
        self._last_status = (0.0, 0.0)  # (sim_t, wall_t)

    # ------------------------------------------------------------------
    # Setup (on the first physics step, once the model exists)
    # ------------------------------------------------------------------

    def attach(self, sim) -> None:
        import time

        self.sim = sim
        model = sim.root_model
        self.dt = sim.sim_dt
        self.truth_every = max(1, round(1.0 / (TRUTH_RATE_HZ * self.dt)))
        self.video_every = max(1, round(1.0 / (self.video_fps * self.dt)))
        self.still_every = max(1, round(STILL_FRAME_PERIOD_S / self.dt))
        self.status_every = max(1, round(STATUS_PERIOD_S / self.dt))
        self.checkpoint_every = max(1, round(TRUTH_CHECKPOINT_PERIOD_S / self.dt))

        self.qpos_adr = int(sim.robot_qpos_addr)
        self.qvel_adr = int(sim.robot_qvel_addr)
        self.pelvis_id = int(model.jnt_bodyid[sim.robot_freejoint_id])
        root = model.body_rootid[self.pelvis_id]
        self.robot_mass = float(sum(model.body_mass[b] for b in range(model.nbody) if model.body_rootid[b] == root))
        self.wrist_ids = {side: self._body_id(f"{side}_wrist_yaw_link") for side in ("left", "right")}
        self.gantry = sim.virtual_gantry

        # Video and stills are rendered and encoded on their own thread (see
        # FrameWorker); this thread only hands it a copy of the scene.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        self.frames = FrameWorker(model, self.width, self.height, self.video_fps, self.pelvis_id, self.qpos_adr)
        self.frames.start()
        self.video_path = self.run_dir / "video.mp4"
        # Both views side by side: (2 * width) x height; setup.mp4 at half size.
        self.frames.open_sink(self.run_dir / "setup.mp4", self.width, self.height // 2)
        self._still_due = False

        now = time.time()
        self._wall_start = now
        self._last_status = (sim.time(), now)
        self.events.emit(
            "sim_ready",
            dt=self.dt,
            robot_mass_kg=self.robot_mass,
            gantry_enabled=bool(self.gantry and self.gantry.enabled),
            video=str(self.video_path),
        )
        logger.info(f"[sim2sim] harness attached: dt={self.dt}, robot mass {self.robot_mass:.1f} kg")

    def _body_id(self, suffix: str) -> int:
        model = self.sim.root_model
        for b in range(model.nbody):
            if model.body(b).name.endswith(suffix):
                return b
        raise KeyError(f"No MuJoCo body ending with '{suffix}'")

    # ------------------------------------------------------------------
    # Physics-step hooks
    # ------------------------------------------------------------------

    def before_step(self, sim) -> None:
        if self.sim is None:
            self.attach(sim)
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            self._handle_command(command)
        if self.quit_requested:
            # DirectSimulation.run() treats KeyboardInterrupt as a clean stop.
            raise KeyboardInterrupt
        t = sim.time()
        if self._deploy is not None:
            self._advance_deploy(t)
        if self._schedule is not None:
            self._advance_schedule(t)
        self._apply_pushes(t)

    def after_step(self, sim) -> None:
        self._step += 1
        if self._step % self.truth_every == 0:
            self._check_fall()
            if self._record_request is not None:
                self._advance_record_request()
            if self.recording:
                self._record_truth()
        if self._step % self.video_every == 0:
            self._write_video_frame()
        if self.recording and self._step % self.still_every == 0:
            self._save_still()
        if self._step % self.status_every == 0:
            self._emit_status()
        if self.recording and self._step % self.checkpoint_every == 0:
            self._save_truth(final=False)

    # ------------------------------------------------------------------
    # Commands from the orchestrator
    # ------------------------------------------------------------------

    def enqueue(self, command: dict) -> None:
        self.commands.put(command)

    def _handle_command(self, command: dict) -> None:
        name = command.get("cmd")
        if name == "deploy":
            self._deploy = {"stage": "wait_lowcmd", "since": None, "lowerings": 0, "next": 0.0}
            self.events.emit("deploy_started", t_sim=self.sim.time())
        elif name == "push":
            self._start_push(command["body"], command["force"], float(command["duration"]), self.sim.time())
        elif name == "force_schedule":
            t0 = self.sim.time()
            self._schedule = {
                "t0": t0,
                "cycle": float(command["cycle_s"]),
                "pushes": [(float(a), float(d), np.asarray(f, dtype=float)) for a, d, f in command["pushes"]],
                "next": 0,
                "k": 0,
            }
            self.events.emit("force_schedule_started", t_sim=t0, cycle_s=command["cycle_s"], pushes=command["pushes"])
        elif name == "label":
            self.label = command["text"]
        elif name == "record":
            if not self.recording and self._record_request is None:
                t = self.sim.time()
                self._record_request = {"requested": t, "stable_since": None, "deadline": t + RECORD_MAX_WAIT_S}
        elif name in ("quit", "eof"):
            self.quit_requested = True
        else:
            self.events.emit("unknown_command", command=command)

    # ------------------------------------------------------------------
    # Gantry deploy: lower until loaded, hold, release
    # ------------------------------------------------------------------

    def _advance_deploy(self, t: float) -> None:
        d = self._deploy
        if d["stage"] == "wait_lowcmd":
            if self._lowcmd_kp_mean() > 0.0:
                d["since"] = t if d["since"] is None else d["since"]
                if t - d["since"] >= DEPLOY_WAIT_FOR_LOWCMD_S:
                    d["stage"], d["next"] = "lowering", t
                    self.events.emit("gantry_lowering", t_sim=t, length=self.gantry.length)
            else:
                d["since"] = None
        elif d["stage"] == "lowering":
            weight = self.robot_mass * GRAVITY
            band_z = float(self.sim.applied_forces[self.gantry.body_link_id, 2])
            loaded = (
                band_z <= DEPLOY_MAX_BAND_FRACTION * weight
                and sum(self._foot_grf()) >= DEPLOY_MIN_FEET_FRACTION * weight
            )
            if loaded:
                d["loaded_since"] = d.get("loaded_since") or t
                if t - d["loaded_since"] >= DEPLOY_LOADED_FOR_S:
                    d["stage"], d["hold_until"] = "holding", t + DEPLOY_HOLD_S
                    self.events.emit(
                        "feet_loaded", t_sim=t, lowerings=d["lowerings"], grf=self._foot_grf(), band_force_z=band_z
                    )
                return
            d["loaded_since"] = None
            if t >= d["next"]:
                if d["lowerings"] >= DEPLOY_MAX_LOWERINGS:
                    self.events.emit("deploy_failed", t_sim=t, reason="feet never carried the load")
                    self._deploy = None
                    return
                self.gantry.handle_command(
                    GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": DEPLOY_LOWER_STEP_M})
                )
                d["lowerings"] += 1
                d["next"] = t + DEPLOY_LOWER_PERIOD_S
        elif d["stage"] == "holding" and t >= d["hold_until"]:
            residual = np.array(self.sim.applied_forces[self.gantry.body_link_id, :3], dtype=float)
            self.gantry.handle_command(GantryCommandData(GantryCommand.TOGGLE))  # same path as key 9
            # On release the classic backend leaves the last band force in
            # xfrc_applied. With a viewer open, viewer.sync() zeroes it within a
            # frame; headless nothing does, so clear it here.
            self.sim.applied_forces[self.gantry.body_link_id, :] = 0.0
            self._released = True
            self._deploy = None
            self.events.emit(
                "gantry_released",
                t_sim=t,
                band_force_at_release=residual,
                grf=self._foot_grf(),
                pelvis_z=float(self.sim.root_data.qpos[self.qpos_adr + 2]),
            )

    # ------------------------------------------------------------------
    # Pushes (world-frame force at the body's centre of mass)
    # ------------------------------------------------------------------

    def _start_push(self, body: str, force, duration: float, start: float) -> None:
        push = {"body": body, "force": np.asarray(force, dtype=float), "start": start, "end": start + duration}
        self._pushes.append(push)
        self.events.emit("push_started", t_sim=start, body=body, force=push["force"], duration=duration)

    def _advance_schedule(self, t: float) -> None:
        """Start every scheduled push whose time has come (both wrists), cycling forever."""
        sch = self._schedule
        while True:
            start, duration, force = sch["pushes"][sch["next"]]
            t_start = sch["t0"] + sch["k"] * sch["cycle"] + start
            if t < t_start:
                return
            for body in ("left", "right"):
                self._start_push(body, force, duration, t_start)
            sch["next"] += 1
            if sch["next"] == len(sch["pushes"]):
                sch["next"], sch["k"] = 0, sch["k"] + 1

    def _apply_pushes(self, t: float) -> None:
        if not self._pushes:
            return
        xfrc = self.sim.root_data.xfrc_applied
        active = []
        for push in self._pushes:
            body = self.wrist_ids[push["body"]]
            if t < push["end"]:
                xfrc[body, :3] = push["force"]
                active.append(push)
            else:
                xfrc[body, :] = 0.0
                self.events.emit("push_ended", t_sim=t, body=push["body"])
        self._pushes = active

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    def _lowcmd_kp_mean(self) -> float:
        bridge = getattr(self.sim.bridge, "robot_bridge", None) if self.sim.bridge else None
        low_cmd = getattr(bridge, "low_cmd", None)
        if not low_cmd:
            return 0.0
        try:
            return float(np.mean(np.asarray(low_cmd.kp, dtype=float)))
        except (TypeError, ValueError):
            return 0.0

    def _foot_grf(self) -> tuple[float, float]:
        bridge = getattr(self.sim.bridge, "robot_bridge", None) if self.sim.bridge else None
        if bridge is None:
            return 0.0, 0.0
        left, right = bridge._get_foot_grf_z()
        return float(left), float(right)

    def _pelvis_state(self):
        data = self.sim.root_data
        pos = data.qpos[self.qpos_adr : self.qpos_adr + 3].copy()
        quat_wxyz = data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7].copy()
        lin_vel_w = data.qvel[self.qvel_adr : self.qvel_adr + 3].copy()
        ang_vel_b = data.qvel[self.qvel_adr + 3 : self.qvel_adr + 6].copy()
        return pos, quat_wxyz, lin_vel_w, ang_vel_b

    @staticmethod
    def _tilt_deg(quat_wxyz) -> float:
        w, x, y, z = quat_wxyz
        cos_tilt = 1.0 - 2.0 * (x * x + y * y)  # z-axis of body dotted with world z
        return float(np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0))))

    def _record_truth(self) -> None:
        import time

        sim, data = self.sim, self.sim.root_data
        pos, quat, lin_vel_w, ang_vel_b = self._pelvis_state()
        bridge = sim.bridge.robot_bridge if sim.bridge else None
        row = {
            "t_wall": time.time(),
            "t_sim": sim.time(),
            "pelvis_pos": pos,
            "pelvis_quat_wxyz": quat,
            "pelvis_lin_vel_world": lin_vel_w,
            "pelvis_ang_vel_body": ang_vel_b,
            "dof_pos": _to_numpy(sim.dof_pos).reshape(-1),
            "dof_vel": _to_numpy(sim.dof_vel).reshape(-1),
            "torque": np.asarray(bridge.torques, dtype=float).copy() if bridge else np.zeros(0),
            "lowcmd_kp_mean": self._lowcmd_kp_mean(),
            "foot_grf_z": np.array(self._foot_grf()),
            "left_wrist_pos": data.xpos[self.wrist_ids["left"]].copy(),
            "left_wrist_quat_wxyz": data.xquat[self.wrist_ids["left"]].copy(),
            "right_wrist_pos": data.xpos[self.wrist_ids["right"]].copy(),
            "right_wrist_quat_wxyz": data.xquat[self.wrist_ids["right"]].copy(),
            "gantry_enabled": bool(self.gantry and self.gantry.enabled),
            "gantry_xfrc": np.array(sim.applied_forces[self.gantry.body_link_id, :3], dtype=float)
            if self.gantry
            else np.zeros(3),
            "ncon": int(data.ncon),  # active contacts: physics cost scales with this
            "solver_niter": int(data.solver_niter[0]),
            "push_force_left": data.xfrc_applied[self.wrist_ids["left"], :3].copy(),
            "push_force_right": data.xfrc_applied[self.wrist_ids["right"], :3].copy(),
        }
        for key, value in row.items():
            self._truth.setdefault(key, []).append(value)

    def _check_fall(self) -> None:
        """Fall detection runs from gantry release on, whether or not recording has started."""
        if not self._released or self._fallen:
            return
        pos, quat, _, _ = self._pelvis_state()
        tilt = self._tilt_deg(quat)
        if pos[2] < FALL_PELVIS_Z_M or tilt > FALL_TILT_DEG:
            self._fallen = True
            self.events.emit("fall", t_sim=self.sim.time(), pelvis_z=float(pos[2]), tilt_deg=tilt)

    # ------------------------------------------------------------------
    # Recording start: wait until the robot is stable on its feet
    # ------------------------------------------------------------------

    def _advance_record_request(self) -> None:
        req = self._record_request
        t = self.sim.time()
        _, quat, lin_vel_w, _ = self._pelvis_state()
        speed = float(np.linalg.norm(lin_vel_w[:2]))
        tilt = self._tilt_deg(quat)
        if speed < RECORD_MAX_SPEED_M_S and tilt < RECORD_MAX_TILT_DEG:
            if req["stable_since"] is None:
                req["stable_since"] = t
            if t - req["stable_since"] >= RECORD_STABLE_FOR_S:
                self._start_recording(stable=True, speed=speed, tilt=tilt)
                return
        else:
            req["stable_since"] = None
        if t >= req["deadline"]:
            self._start_recording(stable=False, speed=speed, tilt=tilt)

    def _start_recording(self, stable: bool, speed: float, tilt: float) -> None:
        t = self.sim.time()
        waited = t - self._record_request["requested"]
        self._record_request = None
        self.frames.open_sink(self.video_path, 2 * self.width, self.height)
        self.recording = True
        pos, _, _, _ = self._pelvis_state()
        self.events.emit(
            "recording_started",
            t_sim=t,
            stable=stable,
            waited_s=waited,
            pelvis_speed=speed,
            tilt_deg=tilt,
            pelvis_z=float(pos[2]),
        )
        logger.info(f"[sim2sim] recording started at sim t={t:.2f}s (stable={stable}, waited {waited:.2f}s)")

    def _save_truth(self, final: bool) -> None:
        if not self._truth:
            return
        arrays = {key: np.asarray(values) for key, values in self._truth.items()}
        tmp = self.run_dir / "sim_truth.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(self.run_dir / "sim_truth.npz")
        if final:
            logger.info(f"[sim2sim] ground truth saved ({len(self._truth['t_sim'])} samples)")

    def _emit_status(self) -> None:
        import time

        t_sim, t_wall = self.sim.time(), time.time()
        prev_sim, prev_wall = self._last_status
        rtf = (t_sim - prev_sim) / max(t_wall - prev_wall, 1e-6)
        self._last_status = (t_sim, t_wall)
        pos, quat, _, _ = self._pelvis_state()
        self.events.emit(
            "status",
            t_sim=t_sim,
            rtf=rtf,
            pelvis_z=float(pos[2]),
            tilt_deg=self._tilt_deg(quat),
            gantry_enabled=bool(self.gantry and self.gantry.enabled),
            gantry_length=float(self.gantry.length) if self.gantry else None,
            label=self.label,
        )

    # ------------------------------------------------------------------
    # Video
    # ------------------------------------------------------------------

    def _overlay_lines(self) -> list[str]:
        pos, quat, lin_vel_w, _ = self._pelvis_state()
        lines = [
            f"t={self.sim.time():6.2f}s  {self.label}",
            f"pelvis z={pos[2]:.2f}m tilt={self._tilt_deg(quat):4.1f}deg v=({lin_vel_w[0]:+.2f},{lin_vel_w[1]:+.2f})",
        ]
        if self.gantry and self.gantry.enabled:
            lines.append(f"GANTRY on (length {self.gantry.length:.1f} m)")
        if self._pushes:
            lines.append("PUSH " + ", ".join(f"{p['body']} {np.round(p['force'], 1).tolist()}N" for p in self._pushes))
        if self._fallen:
            lines.append("FALL DETECTED")
        if not self.recording:
            lines.append("SETUP (recording starts once the policy is on and the robot is stable)")
        return lines

    def _write_video_frame(self) -> None:
        still = None
        if self._still_due:
            still = self.frames_dir / f"t{self.sim.time():07.2f}.jpg"
            self._still_due = False
        self.frames.submit(self.sim.root_data, self._overlay_lines(), self.recording, still)

    def _save_still(self) -> None:
        self._still_due = True  # taken from the next video frame

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def close(self) -> None:
        if self.sim is not None:
            self._save_truth(final=True)
            self.frames.finish()
        self.events.emit(
            "sim_exit", fell=self._fallen, released=self._released, recorded=self.recording, steps=self._step
        )
        self.events.close()


class FrameWorker(threading.Thread):
    """Renders, labels and encodes the video frames and stills off the physics thread.

    In the physics loop these cost enough that, on a throttling laptop, sim time
    fell to 0.8-0.9x real time. Now the physics thread only copies the scene
    into one of a few spare MjData buffers and queues it with the overlay text;
    the two renders, the overlay, the setup.mp4 resize, JPEG stills and the
    ffmpeg pipe write happen here. MuJoCo's calls release the GIL, so this runs
    beside physics. Messages are handled in order, so switching from setup.mp4
    to video.mp4 lands exactly between the frames before and after it. The GL
    context is created and freed on this thread, as EGL requires.

    Each view is a portrait frame (960 x 1080 by default) centred on the robot:
    the cameras look at its middle, CAMERA_LOOKAT_DZ below the pelvis (the legs
    reach further below the pelvis than the head above it), and follow it with a
    little smoothing so the gait's bob doesn't shake the frame. The second view
    is from the front, following the robot's heading (smoothed the same way);
    MuJoCo looks along azimuth, so heading + 180 deg puts that camera in front
    of the robot looking back.
    """

    def __init__(self, model, width: int, height: int, fps: int, pelvis_id: int, qpos_adr: int, slots: int = 8):
        super().__init__(name="sim2sim-frames", daemon=True)
        self.model, self.width, self.height, self.fps = model, width, height, fps
        self.pelvis_id, self.qpos_adr = pelvis_id, qpos_adr
        self._free: queue.Queue = queue.Queue()
        for _ in range(slots):
            self._free.put(mujoco.MjData(model))
        self._jobs: queue.Queue = queue.Queue()
        self._warned = False

        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = CAMERA_DISTANCE_M
        self.camera.azimuth = 135.0
        self.camera.elevation = -15.0
        self.front_camera = mujoco.MjvCamera()
        self.front_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.front_camera.distance = CAMERA_DISTANCE_M
        self.front_camera.elevation = -10.0
        self._lookat: np.ndarray | None = None
        self._front_azimuth: float | None = None

    # -- called from the physics thread --------------------------------

    def submit(self, data, lines: list[str], recording: bool, still: Path | None) -> None:
        if not self.is_alive():
            if not self._warned:
                logger.error("[sim2sim] frame worker is not running; video and stills stop here")
                self._warned = True
            return
        buf = self._free.get()  # waits only if the worker is `slots` frames behind
        mujoco.mj_copyData(buf, self.model, data)
        self._jobs.put(("frame", buf, lines, recording, still))

    def open_sink(self, path: Path, width: int, height: int) -> None:
        self._jobs.put(("open", path, width, height))

    def finish(self) -> None:
        self._jobs.put(("stop",))
        self.join(timeout=120)

    # -- the worker ------------------------------------------------------

    def run(self) -> None:
        renderer = mujoco.Renderer(self.model, self.height, self.width)
        sink: VideoSink | None = None
        try:
            while True:
                job = self._jobs.get()
                if job[0] == "stop":
                    break
                if job[0] == "open":
                    if sink is not None:
                        sink.close()
                    sink = VideoSink(job[1], job[2], job[3], self.fps)
                    continue
                _, buf, lines, recording, still = job
                frame = self._render(renderer, buf, lines)
                self._free.put(buf)
                if still is not None:
                    small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(still), small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                if sink is not None:
                    if not recording:
                        frame = cv2.resize(frame, (sink.width, sink.height), interpolation=cv2.INTER_AREA)
                    sink.write(frame)
        except Exception:
            logger.exception("[sim2sim] frame worker failed")
        finally:
            if sink is not None:
                sink.close()
            renderer.close()

    def _render(self, renderer, data, lines: list[str]) -> np.ndarray:
        """[current view with the status overlay | front view], each width x height."""
        target = np.array(data.xpos[self.pelvis_id], dtype=float)
        target[2] += CAMERA_LOOKAT_DZ
        self._lookat = target if self._lookat is None else self._lookat + 0.3 * (target - self._lookat)
        self.camera.lookat[:] = self._lookat
        self.front_camera.lookat[:] = self._lookat
        w, x, y, z = data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7]
        heading = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + 180.0
        if self._front_azimuth is None:
            self._front_azimuth = heading
        else:
            self._front_azimuth += 0.1 * ((heading - self._front_azimuth + 180.0) % 360.0 - 180.0)
        self.front_camera.azimuth = self._front_azimuth

        renderer.update_scene(data, self.camera)
        frame = renderer.render().copy()
        renderer.update_scene(data, self.front_camera)
        front = renderer.render().copy()
        _put_lines(frame, lines)
        _put_lines(front, ["front"])
        return np.hstack([frame, front])


def _put_lines(frame: np.ndarray, lines: list[str]) -> None:
    for i, text in enumerate(lines):
        y = 24 + 22 * i
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


class VideoSink:
    """H.264 MP4 writer fed with RGB frames (ffmpeg pipe; mp4v via OpenCV if ffmpeg is missing)."""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        self.path, self.width, self.height = path, width, height
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg, "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                str(path),
            ]  # fmt: skip
            encoder_cpus = [int(c) for c in os.environ.get("SIM2SIM_ENCODER_CPUS", "").split(",") if c]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                preexec_fn=(lambda: os.sched_setaffinity(0, encoder_cpus)) if encoder_cpus else None,
            )
        else:
            logger.warning("[sim2sim] ffmpeg not on PATH; writing mp4v video (may not play in browsers)")
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame_rgb.tobytes())
        elif self._writer is not None:
            self._writer.write(frame_rgb[:, :, ::-1])

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.close()
            self._proc.wait(timeout=60)
            self._proc = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class MuJoCo(_StockMuJoCo):
    """Stock holosoma MuJoCo simulator with the sim-to-sim harness hooked around each physics step."""

    harness: SimHarness | None = None  # set by sim_runner.py before the simulator is built

    def simulate_at_each_physics_step(self) -> None:
        harness = type(self).harness
        assert harness is not None, "sim_runner.py sets MuJoCo.harness before the simulator is built"
        harness.before_step(self)
        super().simulate_at_each_physics_step()
        harness.after_step(self)
