"""Simulator pelvis localization: ground-truth pelvis pose in sim-to-sim.

The holosoma MuJoCo sim publishes the robot's true pelvis pose on a ZMQ
channel (``holosoma/utils/sim_state.py``, port 5557 by default).
This subscriber receives it in a background thread so the policy can use it
like a motion-capture pelvis pose: xy + yaw define the initialized frame,
and pelvis xy is fed back every tick.

Only the simulator publishes on this channel, so on the real robot the source
is never available and cannot be mistaken for real localization. The same
property makes it a simulator-presence check: see ``BaseArmTrackingPolicy``'s
``is_sim`` guard.

Message schema (JSON, keep in sync with the publisher):
    t                 float  sim time [s]
    source            str    "holosoma_sim"
    pelvis_pos        [3]    pelvis position, world frame [m]
    pelvis_quat_wxyz  [4]    pelvis orientation, world frame
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import zmq
from loguru import logger

SIM_STATE_SOURCE = "holosoma_sim"


class SimStateSub:
    """Background ZMQ subscriber holding the latest simulator pelvis pose."""

    def __init__(self, port: int = 5557, host: str = "localhost", stale_after_s: float = 0.2) -> None:
        self.port = port
        self.host = host
        self.stale_after_s = stale_after_s
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._received_at: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._receive_loop, name="sim-state-sub", daemon=True)
        self._thread.start()

    def _receive_loop(self) -> None:
        context = zmq.Context.instance()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.setsockopt(zmq.RCVTIMEO, 100)
        socket.setsockopt(zmq.CONFLATE, 1)  # keep only the newest message
        socket.connect(f"tcp://{self.host}:{self.port}")
        try:
            while not self._stop.is_set():
                try:
                    message = json.loads(socket.recv_string())
                except zmq.Again:
                    continue
                except (json.JSONDecodeError, zmq.ZMQError) as e:
                    logger.warning(f"Sim state receive failed: {e}")
                    continue
                if message.get("source") != SIM_STATE_SOURCE:
                    continue
                with self._lock:
                    self._latest = message
                    self._received_at = time.time()
        finally:
            socket.close(linger=0)

    def has_recent_pose(self) -> bool:
        with self._lock:
            return self._received_at is not None and time.time() - self._received_at < self.stale_after_s

    def wait_for_pose(self, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.has_recent_pose():
                return True
            time.sleep(0.02)
        return self.has_recent_pose()

    def get_pelvis_pose(self) -> np.ndarray | None:
        """Latest pelvis pose as a 4x4 world-frame transform, or None if missing/stale."""
        with self._lock:
            if (
                self._latest is None
                or self._received_at is None
                or time.time() - self._received_at >= self.stale_after_s
            ):
                return None
            pos = np.asarray(self._latest["pelvis_pos"], dtype=np.float64)
            w, x, y, z = self._latest["pelvis_quat_wxyz"]
        pose = np.eye(4)
        pose[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
        pose[:3, 3] = pos
        return pose

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
