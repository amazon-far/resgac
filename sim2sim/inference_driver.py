#!/usr/bin/env python3
"""Inference side of the automated sim-to-sim test (``hsinference`` env).

Runs the real inference entry point unchanged -- ``run_policy.py`` with its
preset and CLI flags -- and replaces only the human at the keyboard. The policy object, ONNX session, DDS interface, 50 Hz
loop and eval logger are the production ones.

How the keyboard is replaced:

- stdin is a pipe, so the policy skips the "Press Enter" stiff-hold prompt and
  does not start its sshkeyboard listener (same as the upstream e2e test).
- That non-TTY path also auto-starts the policy at tick 0. The driver undoes
  this before the first tick, so the robot starts in stiff hold exactly as it
  does after pressing Enter.
- Key presses from the orchestrator are delivered through
  ``policy.handle_keyboard_button(key)``, the function sshkeyboard calls.

    python sim2sim/inference_driver.py --run-dir DIR --entry run_policy -- inference:<preset> --task.model-path ...

Commands arrive as JSON lines on stdin (see protocol.py). Launched by run.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import runpy
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import holosoma_inference.config  # noqa: F401 -- first, as in run_policy.py: avoids an entry-point import cycle
import numpy as np
import onnxruntime
from holosoma_inference.policies.base import BasePolicy

from protocol import EventLog, start_command_reader

SAMPLE_RATE_HZ = 20.0
VELOCITY_STEP = 0.1  # per w/s/a/d/q/e press (LocomotionMixin)
HEIGHT_STEP = 0.01  # per z/c press (HeightCommandMixin)
KEY_GAP_S = 0.15


class Operator:
    """Presses the policy's keys on command and samples its command state."""

    def __init__(self, run_dir: Path, events: EventLog):
        self.run_dir = run_dir
        self.events = events
        self.policy: Any = None  # the running policy, set in attach()
        self._samples: dict[str, list] = {}
        self._motion_finished = False
        self._was_progressing = False
        self._stopping = False
        self._recording = False  # the command log starts with the sim's recording

    # Called from the patched BasePolicy.run(), before the first tick.
    def attach(self, policy) -> None:
        self.policy = policy
        policy.use_policy_action = False  # undo the non-TTY auto-start: begin in stiff hold
        policy.get_ready_state = False
        task = policy.config.task
        self.events.emit(
            "policy_ready",
            policy_class=type(policy).__name__,
            model_path=str(getattr(task, "model_path", "")),
            ref_motion_path=str(getattr(task, "ref_motion_path", "")),
            motion_length=getattr(policy, "motion_length", None),
            rl_rate=getattr(task, "rl_rate", None),
            interface=getattr(task, "interface", None),
            is_sim=getattr(task, "is_sim", None),
            reference_frame=getattr(policy, "reference_frame", None),
            eval_log_dir=str(getattr(task, "eval_log_dir", "")),
        )
        start_command_reader(self._handle_command)
        threading.Thread(target=self._sample_loop, name="sim2sim-sampler", daemon=True).start()

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def _handle_command(self, command: dict) -> None:
        name = command.get("cmd")
        if self.policy is None:
            self.events.emit("command_ignored", reason="policy not running", command=command)
            return
        if name == "key":
            for _ in range(int(command.get("times", 1))):
                self.press(command["key"])
            self.events.emit("key", key=command["key"], times=command.get("times", 1), state=self.snapshot())
        elif name == "velocity":
            self._set_velocity(command.get("vx", 0.0), command.get("vy", 0.0), command.get("wz", 0.0))
        elif name == "height":
            self._set_height(command["height"])
        elif name == "record":
            self._recording = True
            self.events.emit("recording_started", state=self.snapshot())
        elif name in ("stop", "eof"):
            self.stop()
        else:
            self.events.emit("unknown_command", command=command)

    def press(self, key: str) -> None:
        self.policy.handle_keyboard_button(key)
        time.sleep(KEY_GAP_S)

    def _set_velocity(self, vx: float, vy: float, wz: float) -> None:
        """Reach the target velocity with the same 0.1 key steps an operator uses."""
        p = self.policy
        for target, current, up, down in (
            (vx, float(p.lin_vel_command[0, 0]), "w", "s"),
            (vy, float(p.lin_vel_command[0, 1]), "a", "d"),
            (wz, float(p.ang_vel_command[0, 0]), "e", "q"),
        ):
            presses = round((target - current) / VELOCITY_STEP)
            for _ in range(abs(presses)):
                self.press(up if presses > 0 else down)
        self.events.emit("velocity", requested={"vx": vx, "vy": vy, "wz": wz}, state=self.snapshot())

    def _set_height(self, height: float) -> None:
        p = self.policy
        if not hasattr(p, "_target_base_height"):
            self.events.emit("command_ignored", reason="policy has no height command", command={"height": height})
            return
        presses = round((height - float(p._target_base_height)) / HEIGHT_STEP)
        for _ in range(abs(presses)):
            self.press("z" if presses > 0 else "c")
        self.events.emit("height", requested=height, state=self.snapshot())

    def stop(self) -> None:
        """Press 'o' (stop policy, save the eval log), then exit like Ctrl+C."""
        if self._stopping:
            return
        self._stopping = True
        self.press("o")
        self.events.emit(
            "stopped", state=self.snapshot(), eval_logs=sorted(str(p) for p in self.run_dir.rglob("eval_*.npz"))
        )
        os.kill(os.getpid(), signal.SIGINT)  # entry point's own Ctrl+C handler

    # ------------------------------------------------------------------
    # State sampling
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        p = self.policy
        state: dict[str, Any] = {
            "policy_on": bool(p.use_policy_action),
            "init_state": bool(p.get_ready_state),
            "motion_playing": bool(getattr(p, "motion_clip_progressing", False)),
            "motion_index": int(getattr(p, "tml_motion_ticker", getattr(p, "curr_motion_timestep", 0))),
        }
        if hasattr(p, "lin_vel_command"):
            state["vx"], state["vy"] = (float(v) for v in p.lin_vel_command[0, :2])
        if hasattr(p, "ang_vel_command"):
            state["wz"] = float(p.ang_vel_command[0, 0])
        if hasattr(p, "_target_base_height"):
            state["height"] = float(p._target_base_height)
        return state

    def _sample_loop(self) -> None:
        period = 1.0 / SAMPLE_RATE_HZ
        while True:
            state = self.snapshot()
            state["t_wall"] = time.time()
            if self._recording:
                for key, value in state.items():
                    self._samples.setdefault(key, []).append(value)
            self._check_motion_end(state)
            time.sleep(period)

    def _check_motion_end(self, state: dict) -> None:
        length = getattr(self.policy, "motion_length", None)
        playing = state["motion_playing"]
        reached_end = playing and length is not None and state["motion_index"] >= length - 1
        stopped_playing = self._was_progressing and not playing and state["policy_on"]
        if not self._motion_finished and (reached_end or stopped_playing):
            self._motion_finished = True
            self.events.emit("motion_finished", motion_index=state["motion_index"], motion_length=length)
        self._was_progressing = playing

    def save(self) -> None:
        if self._samples:
            np.savez(self.run_dir / "inference_commands.npz", **{k: np.asarray(v) for k, v in self._samples.items()})


def _force_interface(interface: str) -> None:
    """Pin the policy's DDS interface; the sim bridge publishes on loopback."""
    original_init = BasePolicy.__init__

    def __init__(self, config, *args, **kwargs):
        if getattr(config.task, "interface", interface) != interface:
            config = dataclasses.replace(config, task=dataclasses.replace(config.task, interface=interface))
        original_init(self, config, *args, **kwargs)

    BasePolicy.__init__ = __init__


def _quiet_onnxruntime() -> None:
    """Run ONNX Runtime single-threaded and without spinning.

    Its default thread pool spans every core and keeps spinning between calls.
    On a power-limited machine that lowers every core's clock, including the
    sim's, and the sim falls behind real time (measured: -11 % single-core speed
    with a large-input model, sim at 0.7-0.8x). One thread keeps each call well under
    the 20 ms tick and leaves the outputs unchanged; only scheduling differs.
    """
    original = onnxruntime.InferenceSession

    def session(path, sess_options=None, *args, **kwargs):
        options = sess_options or onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return original(path, options, *args, **kwargs)

    onnxruntime.InferenceSession = session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--entry", required=True, help="'run_policy' or a module path to run")
    parser.add_argument("--interface", default="lo")
    args, entry_args = parser.parse_known_args()
    if entry_args and entry_args[0] == "--":
        entry_args = entry_args[1:]

    events = EventLog(args.run_dir / "events_inference.jsonl", "inference")
    operator = Operator(args.run_dir, events)

    original_run = BasePolicy.run

    def run(self):
        operator.attach(self)
        return original_run(self)

    BasePolicy.run = run
    _force_interface(args.interface)
    _quiet_onnxruntime()

    module = "loco_arm_tracking_inference.run_policy" if args.entry == "run_policy" else args.entry
    sys.argv = [module, *entry_args]
    events.emit("driver_started", entry=module, argv=entry_args)
    exit_code = 0
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        exit_code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:  # noqa: BLE001 -- report every failure to the orchestrator
        events.emit("driver_error", error=repr(e))
        exit_code = 1
    finally:
        operator.save()
        events.emit("driver_exit", exit_code=exit_code)
        events.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)  # skip DDS binding teardown at interpreter exit


if __name__ == "__main__":
    main()
