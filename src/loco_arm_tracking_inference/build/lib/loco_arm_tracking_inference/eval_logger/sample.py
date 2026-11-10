"""EvalSample dataclass — single timestamped snapshot of MuJoCo simulation state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EvalSample:
    """Single timestamped sample of MuJoCo simulation state.

    All array fields default to zero-filled arrays of the correct shape so that
    a sample can be constructed without an active interface (Requirement 1.4).
    """

    timestamp: float = 0.0
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros(29))
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros(29))
    imu_quat_wxyz: np.ndarray = field(default_factory=lambda: np.zeros(4))
    imu_ang_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    extras: dict[str, np.ndarray] | None = None
