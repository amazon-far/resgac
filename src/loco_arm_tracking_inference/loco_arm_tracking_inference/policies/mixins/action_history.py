"""Two-step raw-action history mixin (ACC variants).

Maintains a 2-tick buffer of raw ONNX outputs to feed
``prev_prev_action`` into the observation. Training-side ActionManager
stores raw policy output BEFORE clip/scale/merge, so this mirrors that:
``self._prev_raw_action`` is the t-2 raw action, exposed to obs builders.

Call ``_init_action_history()`` from ``_pre_super_init`` and
``_advance_action_history(action_mujoco_raw)`` once per inference tick
(after the ONNX call, before recording obs).
"""

from __future__ import annotations

import numpy as np


class ActionHistoryMixin:
    """Tracks raw action at t-1 (held) and t-2 (`_prev_raw_action`)."""

    _ACTION_HISTORY_DOFS = 29

    def _init_action_history(self):
        """Initialise mixin state. Call from `_pre_super_init`."""
        self._prev_raw_action = np.zeros(self._ACTION_HISTORY_DOFS)
        self._held_prev_raw_action = np.zeros(self._ACTION_HISTORY_DOFS)

    def _advance_action_history(self, action_mujoco_raw: np.ndarray) -> None:
        """Shift the 2-step ring buffer with this tick's raw ONNX action."""
        self._prev_raw_action = self._held_prev_raw_action.copy()
        self._held_prev_raw_action = action_mujoco_raw.copy()

    # ====================================================================
    # Inference template hook
    # ====================================================================

    def _post_inference_hook(self, action_mujoco_raw: np.ndarray) -> None:
        """Shift the action history each tick before action-state update."""
        super()._post_inference_hook(action_mujoco_raw)
        self._advance_action_history(action_mujoco_raw)
