#!/usr/bin/env python3
"""Headless MuJoCo sim for the automated sim-to-sim test (``hsmujoco`` env).

Same as ``python -m holosoma.run_sim`` (it calls the same ``run_simulation``),
except that the simulator class is ``sim_harness.MuJoCo``, which adds the
automated gantry operator, pushes and recording. Launched by ``run.py``; not
meant to be run by hand.

    python sim2sim/sim_runner.py --run-dir DIR [--video-fps 30] -- simulator:mujoco robot:g1-29dof ...

Everything after ``--`` is passed to holosoma's RunSimConfig parser unchanged.
Commands arrive as JSON lines on stdin (see protocol.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

import tyro
from holosoma.config_types.run_sim import RunSimConfig
from holosoma.utils.eval_utils import init_eval_logging
from holosoma.utils.tyro_utils import TYRO_CONIFG

import sim_harness
from protocol import start_command_reader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=1080)  # per view; portrait 960 x 1080, two side by side
    args, sim_args = parser.parse_known_args()
    if sim_args and sim_args[0] == "--":
        sim_args = sim_args[1:]

    init_eval_logging()
    harness = sim_harness.SimHarness(args.run_dir, args.video_fps, args.width, args.height)
    sim_harness.MuJoCo.harness = harness
    start_command_reader(harness.enqueue)

    config = tyro.cli(RunSimConfig, args=sim_args, config=TYRO_CONIFG)
    if "mujoco" not in config.simulator._target_.lower():
        sys.exit(f"sim2sim needs the MuJoCo simulator, got {config.simulator._target_}")
    config = dataclasses.replace(config, simulator=dataclasses.replace(config.simulator, _target_="sim_harness.MuJoCo"))

    from holosoma.run_sim import run_simulation  # noqa: PLC0415 -- after tyro parse, as in run_sim.py

    exit_code = 0
    try:
        run_simulation(config)
    except SystemExit as e:  # run_simulation exits 1 on simulator errors
        exit_code = e.code if isinstance(e.code, int) else 1
    finally:
        harness.close()
    # Skip interpreter teardown: destroying the EGL context and the DDS binding
    # at exit segfaults, after all outputs are already flushed above.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    main()
