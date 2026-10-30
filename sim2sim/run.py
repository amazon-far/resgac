#!/usr/bin/env python3
"""Automated sim-to-sim test: MuJoCo + the real inference pipeline, no human.

    python sim2sim/run.py walk_v1 --model model.onnx
    python sim2sim/run.py baseline --model model.onnx --preset <inference preset>
    python sim2sim/run.py --list

Starts a fresh headless MuJoCo sim (hsmujoco env; the robot always starts from
the initial pose on the gantry) and the real inference entry point
(hsinference env), then plays the scenario's fixed operator script: stiff
hold, gantry lower/release, ']' , 'm', velocity keys, pushes, 'o'. Each run
writes a self-contained folder under sim2sim_runs/ with video, logs, plots and
a report (see sim2sim/README.md).

Standard library only; runs with any Python 3.8+.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scenarios as sc  # noqa: E402
from protocol import read_events  # noqa: E402

REPO = HERE.parent
PKG_DIR = REPO / "src" / "loco_arm_tracking_inference" / "loco_arm_tracking_inference"
# The children import this repo's packages first, whatever else the envs have installed.
SIM_PYTHONPATH = [REPO / "src" / "holosoma"]
INFERENCE_PYTHONPATH = [REPO / "src" / "holosoma_inference", REPO / "src" / "loco_arm_tracking_inference"]
CONDA_ROOT = Path(os.environ.get("CONDA_ROOT", Path.home() / ".holosoma_deps" / "miniconda3"))
SIM_ENV = os.environ.get("SIM2SIM_SIM_ENV", "hsmujoco")
INFERENCE_ENV = os.environ.get("SIM2SIM_INFERENCE_ENV", "hsinference")
LOCK_PATH = Path("/tmp/holosoma_sim2sim.lock")
SIM_CLOCK_PORT = 5555  # the sim bridge's ZMQ clock; a second sim cannot bind it

READY_TIMEOUT_S = 120.0
DEPLOY_TIMEOUT_S = 60.0
POST_FALL_S = 2.0


class RunAborted(Exception):
    pass


def cpu_layout() -> dict[str, list[int]] | None:
    """Pin the sim, its video encoder and inference to separate CPUs.

    Inference runs on the wall clock at 50 Hz while the sim paces physics to the
    wall clock; if inference load starves the sim's 2 kHz physics thread, sim
    time runs slow and the run is invalid (ONNX Runtime's spinning thread pool
    is enough to do that for large-input models). On the robot there is no sim to
    compete with, so the harness isolates them: the sim gets the two fastest
    cores (P-cores on hybrid CPUs), the encoder the two slowest, inference the
    rest. SIM2SIM_NO_PIN=1 disables this.
    """
    if os.environ.get("SIM2SIM_NO_PIN") == "1" or not hasattr(os, "sched_setaffinity"):
        return None
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 6:
        return None

    def max_freq(cpu: int) -> int:
        try:
            return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq").read_text())
        except (OSError, ValueError):
            return 0

    by_speed = sorted(cpus, key=lambda c: (-max_freq(c), c))
    sim, encoder = sorted(by_speed[:2]), sorted(by_speed[-2:])
    inference = [c for c in cpus if c not in sim and c not in encoder]
    return {"sim": sim, "encoder": encoder, "inference": inference}


def pin_to(cpus: list[int] | None):
    """preexec_fn for Popen: restrict the child (and its children) to these CPUs."""
    if not cpus:
        return None
    return lambda: os.sched_setaffinity(0, cpus)


# ----------------------------------------------------------------------
# Child processes
# ----------------------------------------------------------------------


def env_python(env: str) -> Path:
    python = CONDA_ROOT / "envs" / env / "bin" / "python"
    if not python.exists():
        sys.exit(f"conda env '{env}' not found at {python.parent.parent}")
    return python


def env_vars(env: str, extra_ld: list[Path], pythonpath: list[Path]) -> dict:
    """What `source scripts/source_*_setup.sh` would set, minus the interactive bits."""
    prefix = CONDA_ROOT / "envs" / env
    environ = dict(os.environ)
    environ["PATH"] = f"{prefix / 'bin'}:{environ.get('PATH', '')}"
    environ["CONDA_PREFIX"] = str(prefix)
    environ["CONDA_DEFAULT_ENV"] = env
    environ["LD_LIBRARY_PATH"] = ":".join([environ.get("LD_LIBRARY_PATH", ""), *map(str, extra_ld)]).strip(":")
    environ["PYTHONPATH"] = ":".join([*map(str, pythonpath), environ.get("PYTHONPATH", "")]).strip(":")
    environ["PYTHONUNBUFFERED"] = "1"
    return environ


class Child:
    def __init__(self, name: str, cmd: list[str], env: dict, cwd: Path, log_path: Path, cpus: list[int] | None):
        self.name = name
        self.cmd = cmd
        self.log = open(log_path, "w")  # noqa: SIM115 -- closed in shutdown()
        self.proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
            text=True, start_new_session=True, preexec_fn=pin_to(cpus),
        )  # fmt: skip

    def send(self, **command) -> None:
        if self.alive():
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(json.dumps(command) + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass

    def alive(self) -> bool:
        return self.proc.poll() is None

    def shutdown(self, grace_s: float) -> int:
        """Wait for a clean exit, then SIGINT the process group, then SIGKILL."""
        for sig, wait_s in ((None, grace_s), (signal.SIGINT, 10.0), (signal.SIGKILL, 5.0)):
            if sig is not None and self.alive():
                os.killpg(self.proc.pid, sig)
            try:
                self.proc.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                continue
        self.log.close()
        return self.proc.returncode


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------


class Run:
    def __init__(self, scenario: sc.Scenario, run_dir: Path):
        self.scenario = scenario
        self.run_dir = run_dir
        self.sim: Child | None = None
        self.inference: Child | None = None
        self.events: list[dict] = []
        self._offsets = {"sim": 0, "inference": 0}
        self.fell = False
        self.failure: str | None = None
        self.own_events = open(run_dir / "events_orchestrator.jsonl", "a", buffering=1)  # noqa: SIM115
        self.t0 = time.time()

    def emit(self, event: str, **data) -> None:
        record = {"t": time.time(), "src": "orchestrator", "event": event, **data}
        self.own_events.write(json.dumps(record) + "\n")
        self.events.append(record)

    def poll(self) -> list[dict]:
        new = []
        for source in ("sim", "inference"):
            events, self._offsets[source] = read_events(self.run_dir / f"events_{source}.jsonl", self._offsets[source])
            new.extend(events)
        for event in new:
            self.events.append(event)
            if event["event"] == "fall" and not self.fell:
                self.fell = True
                print(
                    f"  !! fall at sim t={event['t_sim']:.2f}s (pelvis z={event['pelvis_z']:.2f}, tilt={event['tilt_deg']:.0f} deg)"
                )
            elif event["event"] in ("deploy_failed", "driver_error"):
                print(f"  !! {event['event']}: {event.get('reason') or event.get('error')}")
        return new

    def check_children(self) -> None:
        for child in (self.sim, self.inference):
            if child is not None and not child.alive():
                raise RunAborted(
                    f"{child.name} exited unexpectedly (code {child.proc.returncode}); see {child.name}.log"
                )

    def wait_for(self, event_name: str, timeout: float, src: str | None = None, abort_on_fall: bool = False) -> dict:
        deadline = time.time() + timeout
        start_index = len(self.events)
        while time.time() < deadline:
            self.poll()
            for event in self.events[start_index:]:
                if event["event"] == event_name and (src is None or event["src"] == src):
                    return event
            if abort_on_fall and self.fell:
                raise _Fell()
            self.check_children()
            time.sleep(0.05)
        raise RunAborted(f"timed out after {timeout:.0f}s waiting for '{event_name}'")

    def sleep(self, seconds: float) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.poll()
            if self.fell:
                raise _Fell()
            self.check_children()
            time.sleep(min(0.05, max(0.0, deadline - time.time())))

    # -- scenario steps ------------------------------------------------

    def execute(self, step) -> None:
        assert self.sim is not None and self.inference is not None
        self.emit("step", step=type(step).__name__, args=dataclasses.asdict(step))
        if isinstance(step, sc.Label):
            print(f"  [{time.time() - self.t0:6.1f}s] {step.text}")
            self.sim.send(cmd="label", text=step.text)
            self.emit("phase", label=step.text)
        elif isinstance(step, sc.Wait):
            self.sleep(step.seconds)
        elif isinstance(step, sc.StartRecording):
            self.sim.send(cmd="record")
            started = self.wait_for("recording_started", 15.0, src="sim", abort_on_fall=True)
            self.inference.send(cmd="record")  # command log starts with the sim's data
            note = "" if started["stable"] else " (robot not stable within 5 s; recording anyway)"
            print(f"           recording started{note}")
        elif isinstance(step, sc.Deploy):
            self.sim.send(cmd="deploy")
            released = self.wait_for("gantry_released", DEPLOY_TIMEOUT_S, src="sim")
            force = released.get("band_force_at_release")
            print(f"           gantry released (band force at release {force} N, cleared)")
        elif isinstance(step, sc.Key):
            self.inference.send(cmd="key", key=step.key, times=step.times)
            self.wait_for("key", 10.0, src="inference")
        elif isinstance(step, sc.Velocity):
            self.inference.send(cmd="velocity", vx=step.vx, vy=step.vy, wz=step.wz)
            self.wait_for("velocity", 10.0, src="inference")
        elif isinstance(step, sc.Height):
            self.inference.send(cmd="height", height=step.height)
            self.wait_for("height", 10.0, src="inference")
        elif isinstance(step, sc.ForceSchedule):
            self.sim.send(cmd="force_schedule", pushes=[list(p) for p in step.pushes], cycle_s=step.cycle_s)
            print(f"           force schedule started ({len(step.pushes)} pushes per {step.cycle_s:.0f} s cycle)")
        elif isinstance(step, sc.Push):
            for body in ("left", "right") if step.body == "both" else (step.body,):
                self.sim.send(cmd="push", body=body, force=list(step.force), duration=step.duration)
        elif isinstance(step, sc.WaitMotionEnd):
            self.wait_for("motion_finished", step.timeout, src="inference", abort_on_fall=True)
        elif isinstance(step, sc.Stop):
            self.stop_inference()
        else:
            raise TypeError(f"unknown scenario step {step!r}")

    def stop_inference(self) -> None:
        self.poll()
        already_exited = any(e["event"] == "driver_exit" for e in self.events)
        if self.inference is not None and self.inference.alive() and not already_exited:
            self.inference.send(cmd="stop")
            try:
                self.wait_for("driver_exit", 30.0, src="inference")
            except RunAborted:
                pass


class _Fell(Exception):
    pass


def git_info(path: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    status = git("status", "--porcelain")
    return {
        "repo": top,
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": len(status.splitlines()) if status else 0,
    }


def module_dir(python: Path, module: str, environ: dict) -> Path | None:
    result = subprocess.run(
        [str(python), "-c", f"import {module}, os; print(os.path.dirname({module}.__file__))"],
        capture_output=True, text=True, env=environ,
    )  # fmt: skip
    return Path(result.stdout.strip()) if result.returncode == 0 and result.stdout.strip() else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    """Paths are taken as given, else relative to the repo root, else to loco_arm_tracking_inference/."""
    for candidate in (Path(path), REPO / path, PKG_DIR / path):
        if candidate.exists():
            return candidate.resolve()
    sys.exit(f"File not found: {path} (also tried under {REPO} and {PKG_DIR})")


def preflight() -> None:
    lock = open(LOCK_PATH, "w")  # noqa: SIM115 -- held for the process lifetime
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("Another sim2sim run is active (DDS and ZMQ ports are shared; runs cannot overlap).")
    globals()["_LOCK"] = lock
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", SIM_CLOCK_PORT))
        except OSError:
            sys.exit(
                f"Port {SIM_CLOCK_PORT} is in use: stop the other MuJoCo sim first (it would share DDS with this run)."
            )
    stray = subprocess.run(
        ["pgrep", "-af", "run_policy|run_sim"], capture_output=True, text=True
    )
    others = [line for line in stray.stdout.splitlines() if "sim2sim" not in line and "pgrep" not in line]
    if others:
        sys.exit(
            "Other sim/inference processes are running and would share DDS with this run:\n  " + "\n  ".join(others)
        )


def build_commands(scenario: sc.Scenario, args, run_dir: Path) -> tuple[list[str], list[str], dict]:
    model = resolve(args.model or scenario.model)
    motion = resolve(args.motion or scenario.motion)
    inference_dir = run_dir / "inference"
    inference_dir.mkdir()

    sim_cmd = [
        str(env_python(SIM_ENV)), str(HERE / "sim_runner.py"), "--run-dir", str(run_dir), "--",
        *scenario.sim_args,
        "--training.headless", "True",
        "--viewer-dt", "1e9",  # no viewer: skip render() calls
        "--simulator.config.external-pusher.enabled", "False",  # pushes come from the scenario only
    ]  # fmt: skip

    if scenario.entry == "run_policy":
        entry_args = [
            f"inference:{args.preset or scenario.preset}",
            "--task.model-path", str(model),
            "--task.ref-motion-path", str(motion),
            "--task.interface", "lo",
            "--task.enable-eval-logging",
            "--task.eval-log-dir", str(inference_dir),
        ]  # fmt: skip
        if args.is_sim:
            entry_args.append("--task.is-sim")
    else:
        entry_args = ["--model-path", str(model), "--motion-path", str(motion)]
    entry_args += [*scenario.entry_args, *args.extra]

    inference_cmd = [
        str(env_python(INFERENCE_ENV)), str(HERE / "inference_driver.py"),
        "--run-dir", str(run_dir), "--entry", scenario.entry, "--", *entry_args,
    ]  # fmt: skip
    files = {"model": str(model), "model_sha256": sha256(model), "motion": str(motion)}
    return sim_cmd, inference_cmd, files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", help="scenario or suite names, run in order (see --list)")
    parser.add_argument("--list", action="store_true", help="list scenarios and suites and exit")
    parser.add_argument("--model", help="ONNX model (required)")
    parser.add_argument("--preset", help="inference preset without 'inference:' (run_policy scenarios)")
    parser.add_argument("--motion", help="reference motion .npz (default: the scenario's)")
    parser.add_argument(
        "--is-sim", action="store_true", help="pass --task.is-sim (pelvis height fixed at 0.8 m instead of leg FK)"
    )
    parser.add_argument("--tag", help="suffix for the run folder name")
    parser.add_argument("--out", type=Path, default=REPO / "sim2sim_runs", help="parent folder for run outputs")
    parser.add_argument("--no-analyze", action="store_true", help="skip the analysis step")
    args, extra = parser.parse_known_args()
    args.extra = extra[1:] if extra[:1] == ["--"] else extra

    if args.list or not args.scenarios:
        for s in sc.SCENARIOS.values():
            print(f"{s.name:30s} {s.description}")
        print()
        for name, members in sc.SUITES.items():
            print(f"suite {name:24s} {' '.join(members)}")
        return 0
    if not args.model:
        sys.exit("--model <onnx> is required")
    names: list[str] = []
    for name in args.scenarios:
        if name in sc.SUITES:
            names.extend(sc.SUITES[name])
        elif name in sc.SCENARIOS:
            names.append(name)
        else:
            sys.exit(f"Unknown scenario or suite '{name}'. Available: {', '.join([*sc.SCENARIOS, *sc.SUITES])}")

    preflight()
    results = []
    try:
        for name in names:
            summary, run_dir = run_one(sc.SCENARIOS[name], args)
            results.append((name, summary, run_dir))
    except KeyboardInterrupt:
        print("interrupted; remaining scenarios skipped")
        return 130
    if len(results) > 1:
        print("\nscenario                       verdict  folder")
        for name, summary, run_dir in results:
            verdict = summary["verdict"] if summary else ("-" if args.no_analyze else "ERROR")
            print(f"{name:30s} {verdict:8s} {run_dir.name}")
    return 0 if all(s and s["verdict"] == "PASS" for _, s, _ in results) or args.no_analyze else 1


def run_one(scenario: sc.Scenario, args) -> tuple[dict | None, Path]:
    """Run one scenario end to end; returns (summary or None, run folder)."""
    model_stem = Path(args.model or scenario.model).stem
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{scenario.name}_{model_stem}" + (f"_{args.tag}" if args.tag else "")
    run_dir = (args.out / name).resolve()
    run_dir.mkdir(parents=True)
    sim_cmd, inference_cmd, files = build_commands(scenario, args, run_dir)

    sim_env = env_vars(SIM_ENV, [CONDA_ROOT / "envs" / SIM_ENV / "lib"], SIM_PYTHONPATH)
    sim_env["MUJOCO_GL"] = "egl"
    inference_env = env_vars(
        INFERENCE_ENV, [CONDA_ROOT / "envs" / INFERENCE_ENV / "lib/python3.10/site-packages/lib"], INFERENCE_PYTHONPATH
    )
    cpus = cpu_layout()
    if cpus:
        sim_env["SIM2SIM_ENCODER_CPUS"] = ",".join(map(str, cpus["encoder"]))
    sim_code = module_dir(env_python(SIM_ENV), "holosoma", sim_env)
    inference_code = module_dir(env_python(INFERENCE_ENV), "holosoma_inference", inference_env)
    config = {
        "scenario": dataclasses.asdict(scenario),
        "argv": sys.argv,
        "files": files,
        "is_sim": args.is_sim,
        "cpu_affinity": cpus,
        "sim_command": sim_cmd,
        "inference_command": inference_cmd,
        "code": {
            "repo": git_info(REPO),
            "sim_holosoma": {"path": str(sim_code), **git_info(sim_code)} if sim_code else None,
            "inference_holosoma_inference": {"path": str(inference_code), **git_info(inference_code)}
            if inference_code
            else None,
        },
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"sim2sim {scenario.name}: {files['model']}")
    print(f"  run dir: {run_dir}")
    run = Run(scenario, run_dir)
    interrupted = False
    try:
        run.sim = Child("sim", sim_cmd, sim_env, run_dir, run_dir / "sim.log", cpus["sim"] if cpus else None)
        run.wait_for("sim_ready", READY_TIMEOUT_S, src="sim")
        run.inference = Child(
            "inference", inference_cmd, inference_env, run_dir / "inference", run_dir / "inference.log",
            cpus["inference"] if cpus else None,
        )  # fmt: skip
        run.wait_for("policy_ready", READY_TIMEOUT_S, src="inference")
        deadline = time.time() + scenario.timeout_s
        for step in scenario.steps:
            if time.time() > deadline:
                raise RunAborted(f"scenario timeout ({scenario.timeout_s:.0f}s)")
            run.execute(step)
    except _Fell:
        run.emit("phase", label="fallen")
        if run.sim is not None:
            run.sim.send(cmd="label", text="FALLEN")
        time.sleep(POST_FALL_S)
        run.poll()
    except RunAborted as e:
        run.failure = str(e)
        print(f"  !! aborted: {e}")
    except KeyboardInterrupt:
        interrupted = True
        run.failure = "interrupted (Ctrl+C)"
        print("  !! interrupted, shutting down")
    finally:
        run.stop_inference()
        if run.inference is not None:
            run.inference.shutdown(grace_s=10.0)
        if run.sim is not None:
            run.sim.send(cmd="quit")
            run.sim.shutdown(grace_s=60.0)  # video encoder flush
        run.poll()
        run.emit("run_end", failure=run.failure, fell=run.fell, interrupted=interrupted)
        run.own_events.close()
        merged = sorted(run.events, key=lambda e: e["t"])
        with open(run_dir / "events.jsonl", "w") as f:
            for event in merged:
                f.write(json.dumps(event) + "\n")

    if interrupted:
        raise KeyboardInterrupt
    latest = args.out / "latest"
    if latest.is_symlink() or not latest.exists():
        latest.unlink(missing_ok=True)
        latest.symlink_to(run_dir.name)
    if args.no_analyze:
        print(f"  done (analysis skipped): {run_dir}")
        return None, run_dir
    analysis = subprocess.run(
        [str(env_python(SIM_ENV)), str(HERE / "analyze.py"), str(run_dir)], env=sim_env, capture_output=True, text=True
    )
    (run_dir / "analysis.log").write_text(analysis.stdout + analysis.stderr)
    if analysis.returncode != 0:
        print(f"  !! analysis failed, see {run_dir / 'analysis.log'}")
        return None, run_dir
    summary = json.loads((run_dir / "summary.json").read_text())
    print(f"  verdict: {summary['verdict']}" + (f"  ({'; '.join(summary['reasons'])})" if summary["reasons"] else ""))
    print(f"  report:  {run_dir / 'report.md'}")
    video = run_dir / "video.mp4"
    print(f"  video:   {video if video.exists() else run_dir / 'setup.mp4'}")
    return summary, run_dir


if __name__ == "__main__":
    sys.exit(main())
