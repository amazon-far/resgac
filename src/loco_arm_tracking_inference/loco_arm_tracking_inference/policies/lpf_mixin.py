"""Low-Pass Filter mixin for inference policies.

Provides a discrete first-order EMA filter matching the training-side
LPFResidualArmTrackingAction / LPFLocoArmResidualAction.

Filter formula:
    y[k] = alpha * x[k] + (1 - alpha) * y[k-1]

Alpha per joint group:
    alpha = control_dt / (control_dt + 1 / (2 * pi * f_c))

Default cutoff frequencies: arms 5Hz, torso 3Hz, legs 5Hz.

The filter is applied to the "raw action" vector (legs + clipped/scaled arm
residuals) BEFORE combining with the base controller output, matching the
training-side pipeline exactly.
"""

from __future__ import annotations

import numpy as np

from .arm_tracking_base import MUJOCO_ARM_INDICES

# Joint group index slices (MuJoCo ordering: 12 legs + 3 waist + 14 arms)
_LEG_INDICES = list(range(0, 12))
_TORSO_INDICES = list(range(12, 15))


class LPFMixin:
    """Mixin that adds EMA low-pass filtering to the action pipeline.

    Must be mixed into a policy class that has:
    - self.config.task.rl_rate (control frequency in Hz)
    - self.num_dofs (total DOF count, typically 29)

    Call ``_lpf_init()`` after the parent's setup_policy to initialize buffers.
    Call ``_lpf_filter(raw_action)`` to apply the filter and get filtered output.
    Call ``_lpf_reset()`` to zero the filter state (e.g. on policy start/stop).
    """

    # Default cutoff frequencies matching training config
    _LPF_CUTOFF_FREQS: dict[str, float] = {"arms": 12.5, "torso": 12.5, "legs": 12.5}

    def _lpf_init(self):
        """Initialize LPF filter state and alpha coefficients.

        Uses rl_rate from config to compute control_dt.
        """
        control_dt = 1.0 / self.config.task.rl_rate
        num_dofs = self.num_dofs  # typically 29

        # Build per-DOF alpha vector
        self._lpf_alpha = np.ones(num_dofs, dtype=np.float32)
        print(f"Using LPF")

        for group_name, fc in self._LPF_CUTOFF_FREQS.items():
            print(f"Cut-off frequencies {group_name}: {fc}")

            indices = self._lpf_get_group_indices(group_name)
            a = control_dt / (control_dt + 1.0 / (2.0 * np.pi * fc))
            self._lpf_alpha[indices] = a

        # Filter state
        self._lpf_filtered_prev = np.zeros(num_dofs, dtype=np.float32)

        # Observation buffers (exposed to _build_observation)
        self._lpf_raw_action_buf = np.zeros(num_dofs, dtype=np.float32)
        self._lpf_filtered_action_buf = np.zeros(num_dofs, dtype=np.float32)

    def _lpf_get_group_indices(self, group_name: str) -> list[int]:
        """Resolve DOF indices for a named joint group."""
        if group_name == "arms":
            return list(MUJOCO_ARM_INDICES)
        elif group_name == "legs":
            return _LEG_INDICES
        elif group_name == "torso":
            return _TORSO_INDICES
        else:
            raise ValueError(f"Unknown joint group '{group_name}'.")

    def _lpf_filter(self, raw_action: np.ndarray) -> np.ndarray:
        """Apply EMA filter to the raw action vector.

        Args:
            raw_action: The pre-merge action vector with:
                        raw[leg_indices] = leg_actions (from RL)
                        raw[arm_indices] = clipped & scaled arm residuals
                        Shape: (num_dofs,)

        Returns:
            Filtered action vector of same shape.

        Side-effects:
            Updates _lpf_raw_action_buf and _lpf_filtered_action_buf for
            observation construction.
        """
        
        filtered = (
            self._lpf_alpha * raw_action
            + (1.0 - self._lpf_alpha) * self._lpf_filtered_prev
        )
        self._lpf_filtered_prev[:] = filtered
        self._lpf_raw_action_buf[:] = raw_action
        self._lpf_filtered_action_buf[:] = filtered

        # print(f"raw_action:{raw_action[0:7]}")
        # print(f"filtered:{filtered[0:7]}")
        return filtered

    def _lpf_reset(self):
        """Reset filter state (call on policy start/stop)."""
        self._lpf_filtered_prev[:] = 0.0
        self._lpf_raw_action_buf[:] = 0.0
        self._lpf_filtered_action_buf[:] = 0.0

    def _record_eef_extras(self, ref_left, ref_right):
        """Override to include raw (pre-filter) action in eval log."""
        super()._record_eef_extras(ref_left, ref_right)
        # Append LPF-specific signals to the most recent eval sample
        if self.eval_logger and self.eval_logger._samples:
            sample = self.eval_logger._samples[-1]
            if sample.extras is None:
                sample.extras = {}
            sample.extras["lpf_raw_action"] = self._lpf_raw_action_buf.copy()
            sample.extras["lpf_filtered_action"] = self._lpf_filtered_action_buf.copy()
