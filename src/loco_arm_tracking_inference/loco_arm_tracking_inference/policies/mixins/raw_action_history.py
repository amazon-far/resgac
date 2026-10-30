"""Raw policy-action history a_{T-1} / a_{T-2} (v19_fixed).

Supplies the training terms ``last_raw_action`` (raw a_{T-1}) and
``prev_raw_action`` (raw a_{T-2}), which replace v19's ``last_action``
(arms clipped and scaled) and ``prev_prev_action`` (a_{T-3} in training).
a_{T-1} is ``tml_last_action``; this mixin keeps a_{T-2}. Both restart at
zero with the policy, as training zeroes them at reset.

This is the action-history half of ``GravityTargetMixin`` without the
gravity offset.

Call ``_init_raw_action_history()`` from ``_pre_super_init``.
"""

from __future__ import annotations

import numpy as np


class RawActionHistoryMixin:
    """Tracks the raw a_{T-2}; a_{T-1} is the base policy's ``tml_last_action``."""

    _RAW_ACTION_DOFS = 29

    def _init_raw_action_history(self):
        """Initialise mixin state. Call from `_pre_super_init`."""
        self._raw_action_t2 = np.zeros(self._RAW_ACTION_DOFS)

    def _update_action_state(self, action_mujoco_raw, base_arm_actions):
        # This tick's a_{T-1} becomes next tick's a_{T-2}.
        self._raw_action_t2 = self.tml_last_action.copy()
        super()._update_action_state(action_mujoco_raw, base_arm_actions)

    # tml_last_action is already zeroed on stop by the base policy.
    def _handle_start_policy(self):
        super()._handle_start_policy()
        self._raw_action_t2 = np.zeros(self._RAW_ACTION_DOFS)

    def _handle_stop_policy(self):
        super()._handle_stop_policy()
        self._raw_action_t2 = np.zeros(self._RAW_ACTION_DOFS)

    def _raw_action_history(self) -> tuple[np.ndarray, np.ndarray]:
        """(last_raw_action, prev_raw_action) = (a_{T-1}, a_{T-2}), raw."""
        return self.tml_last_action, self._raw_action_t2
