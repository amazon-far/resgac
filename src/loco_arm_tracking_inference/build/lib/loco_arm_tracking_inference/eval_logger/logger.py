"""EvalLogger — records MuJoCo simulation state per control tick and saves to .npz.

API: ``record()`` per tick, ``save()`` at the end. No ROS2 or motion-capture
dependency: all data comes from ``BaseInterface.get_low_state()`` and an
internal Pinocchio FK engine.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from .fk_engine import EvalFKEngine
from .sample import EvalSample

logger = logging.getLogger(__name__)


class EvalLogger:
    """Lightweight per-tick logger for MuJoCo policy evaluation.

    Parameters
    ----------
    interface:
        A ``BaseInterface`` instance that exposes ``get_low_state()``.
        When *None*, all joint / IMU fields are zero-filled.
    urdf_path:
        Path to the G1 29-DOF URDF.  An empty string disables FK.
    num_joints:
        Number of joints (default 29 for G1).
    """

    def __init__(
        self,
        interface=None,
        urdf_path: str = "",
        num_joints: int = 29,
        is_sim: bool = False,
    ) -> None:
        self._interface = interface
        self._num_joints = num_joints
        self._is_sim = is_sim
        self._samples: list[EvalSample] = []

        # Attempt FK engine creation — failure is non-fatal
        self._fk_engine: EvalFKEngine | None = None
        if urdf_path:
            try:
                self._fk_engine = EvalFKEngine(urdf_path)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to create FK engine from '%s'; FK data will not be logged.",
                    urdf_path,
                    exc_info=True,
                )

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _read_foot_grf_z(self) -> np.ndarray | None:
        """Read per-foot vertical GRF from the sim bridge, if available.

        The MuJoCo bridge packs [left_z, right_z] foot ground-reaction forces
        into ``imu.rpy[0:2]`` — a channel the G1 inference path otherwise
        ignores. This is a sim-only signal, so it is read only when
        ``is_sim`` was set at construction. Returns a length-2 float32 array,
        or None when unavailable (e.g. hardware, or a non-Unitree interface).
        """
        if not self._is_sim:
            return None
        raw = getattr(self._interface, "unitree_interface", None)
        if raw is None:
            return None
        try:
            rpy = raw.read_low_state().imu.rpy
            return np.array([float(rpy[0]), float(rpy[1])], dtype=np.float32)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to read foot GRF from imu.rpy.", exc_info=True)
            return None

    def record(self, extras: dict[str, np.ndarray] | None = None) -> EvalSample:
        """Snapshot simulation state, compute FK, append to buffer.

        Parameters
        ----------
        extras:
            Optional caller-provided arrays (e.g. reference EEF commands).

        Returns
        -------
        The recorded :class:`EvalSample`.
        """
        ts = time.time()

        if self._interface is not None:
            low_state = self._interface.get_low_state()
            joint_pos = low_state[0, 7:36].copy()
            joint_vel = low_state[0, 42:71].copy()
            imu_quat_wxyz = low_state[0, 3:7].copy()
            imu_ang_vel = low_state[0, 39:42].copy()

            # Per-foot vertical GRF (sim-only). The MuJoCo bridge packs
            # [left_z, right_z] into imu.rpy[0:2], an otherwise unused
            # channel. Real hardware never populates this, so only read it
            # when is_sim was set at construction.
            foot_grf_z = self._read_foot_grf_z()
            if foot_grf_z is not None:
                extras = {**(extras or {}), "foot_grf_z": foot_grf_z}
        else:
            joint_pos = np.zeros(self._num_joints)
            joint_vel = np.zeros(self._num_joints)
            imu_quat_wxyz = np.zeros(4)
            imu_ang_vel = np.zeros(3)

        # Compute FK if engine is available and interface provided state
        if self._fk_engine is not None and self._interface is not None:
            base_pos = low_state[0, 0:3].copy()
            # Convert wxyz → xyzw for Pinocchio
            base_quat_xyzw = imu_quat_wxyz[[1, 2, 3, 0]]
            try:
                fk_results = self._fk_engine.compute_eef_poses(
                    joint_pos, base_pos, base_quat_xyzw,
                )
                if extras is None:
                    extras = fk_results
                else:
                    extras = {**fk_results, **extras}
            except Exception:  # noqa: BLE001
                logger.warning("FK computation failed; skipping FK data this tick.", exc_info=True)

        sample = EvalSample(
            timestamp=ts,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            imu_quat_wxyz=imu_quat_wxyz,
            imu_ang_vel=imu_ang_vel,
            extras=extras,
        )
        self._samples.append(sample)
        return sample

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write all buffered samples to a ``.npz`` file.

        Parameters
        ----------
        path:
            Destination file path.  ``.npz`` is appended if missing.
            Parent directories are created automatically.

        Returns
        -------
        Resolved :class:`Path` of the written file.
        """
        try:
            path = Path(path)
            if path.suffix != ".npz":
                path = path.with_suffix(path.suffix + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)

            if not self._samples:
                np.savez(path)
                logger.warning("No samples recorded — wrote empty .npz to %s", path)
                return path

            # Stack core fields
            arrays: dict[str, np.ndarray] = {
                "timestamps": np.array([s.timestamp for s in self._samples]),
                "joint_pos": np.stack([s.joint_pos for s in self._samples]),
                "joint_vel": np.stack([s.joint_vel for s in self._samples]),
                "imu_quat_wxyz": np.stack([s.imu_quat_wxyz for s in self._samples]),
                "imu_ang_vel": np.stack([s.imu_ang_vel for s in self._samples]),
            }

            # Collect all extras keys across all samples
            all_extras_keys: set[str] = set()
            for s in self._samples:
                if s.extras:
                    all_extras_keys.update(s.extras.keys())

            for key in sorted(all_extras_keys):
                values = []
                for s in self._samples:
                    if s.extras and key in s.extras:
                        values.append(s.extras[key])
                    else:
                        # Use zeros matching the shape of the first available value
                        ref = next(
                            (
                                ss.extras[key]
                                for ss in self._samples
                                if ss.extras and key in ss.extras
                            ),
                            None,
                        )
                        if ref is not None:
                            values.append(np.zeros_like(ref))
                arrays[key] = np.stack(values)

            np.savez(path, **arrays)
            logger.info("Saved %d samples to %s", len(self._samples), path)
            return path

        except Exception:  # noqa: BLE001
            logger.error("Failed to save eval log to %s", path, exc_info=True)
            return Path(path)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_samples(self) -> int:
        """Number of samples currently buffered."""
        return len(self._samples)
