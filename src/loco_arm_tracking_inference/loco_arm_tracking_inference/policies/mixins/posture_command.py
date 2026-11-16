"""Trunk posture commands (v19 and later): commanded pelvis / torso gravity direction.

Training (holosoma ``ArmTrackingCommand._write_posture_gravity``) commands
a forward pitch for the pelvis and the torso and gives the actor the gravity
direction each pitch implies, in that body's frame:

    gravity_command(theta) = (sin(theta), 0, -cos(theta))

Upright (theta = 0) is (0, 0, -1), the training default and the value here
until a pitch is commanded. The torso pitch is absolute and equals pelvis +
waist, as in training (which samples the waist bend on top of the pelvis
pitch, so the torso never ends up behind the pelvis).

Keyboard: ``t`` / ``y`` pitch the pelvis forward / back, ``u`` / ``j`` bend the
waist forward / back, and ``p`` returns to upright. The commanded angles are
clamped to the ranges the policy trained on (standing: pelvis 0-15 deg, waist
0-10 deg on top of it) and slew toward the keyed target at the training rate
of 30 deg/s instead of jumping.

Pitching the trunk is trained for standing; while walking, training commands
only a small pitch (pelvis and waist 0-5 deg each), so large angles are
unlikely to be walkable.
"""

from __future__ import annotations

import numpy as np
from termcolor import colored

_PELVIS_PITCH_MAX_DEG = 15.0
_WAIST_PITCH_MAX_DEG = 10.0
_PITCH_STEP_DEG = 2.5
_POSTURE_RATE_DEG_S = 30.0


class PostureCommandMixin:
    """Holds the commanded pelvis / waist pitch and builds the gravity-command terms."""

    PELVIS_PITCH_MAX_DEG = _PELVIS_PITCH_MAX_DEG
    WAIST_PITCH_MAX_DEG = _WAIST_PITCH_MAX_DEG
    PITCH_STEP_DEG = _PITCH_STEP_DEG
    POSTURE_RATE_DEG_S = _POSTURE_RATE_DEG_S

    def _init_posture_command_state(self):
        """Initialise mixin state (upright). Call from ``_pre_super_init``."""
        # Keyed targets, and the slewed values the observation is built from.
        self._pelvis_pitch_target_deg = 0.0
        self._waist_pitch_target_deg = 0.0
        self._pelvis_pitch_command_deg = 0.0
        self._torso_pitch_command_deg = 0.0

    @staticmethod
    def _gravity_command(pitch_deg: float) -> np.ndarray:
        theta = np.deg2rad(pitch_deg)
        return np.array([np.sin(theta), 0.0, -np.cos(theta)], dtype=np.float32)

    def _posture_gravity_commands(self) -> tuple[np.ndarray, np.ndarray]:
        """(pelvis_gravity_command, torso_gravity_command), each (3,)."""
        return (
            self._gravity_command(self._pelvis_pitch_command_deg),
            self._gravity_command(self._torso_pitch_command_deg),
        )

    # ====================================================================
    # Keyboard
    # ====================================================================

    def handle_keyboard_button(self, keycode):
        """Intercept t/y (pelvis), u/j (waist) and p (upright); delegate the rest."""
        if keycode == "t":
            self._step_posture(pelvis=+self.PITCH_STEP_DEG)
        elif keycode == "y":
            self._step_posture(pelvis=-self.PITCH_STEP_DEG)
        elif keycode == "u":
            self._step_posture(waist=+self.PITCH_STEP_DEG)
        elif keycode == "j":
            self._step_posture(waist=-self.PITCH_STEP_DEG)
        elif keycode == "p":
            self._pelvis_pitch_target_deg = 0.0
            self._waist_pitch_target_deg = 0.0
            self._log_posture_command()
        else:
            super().handle_keyboard_button(keycode)

    def _step_posture(self, pelvis: float = 0.0, waist: float = 0.0):
        """Move the keyed target, clamped to the trained forward-pitch ranges."""
        self._pelvis_pitch_target_deg = float(
            np.clip(self._pelvis_pitch_target_deg + pelvis, 0.0, self.PELVIS_PITCH_MAX_DEG)
        )
        self._waist_pitch_target_deg = float(
            np.clip(self._waist_pitch_target_deg + waist, 0.0, self.WAIST_PITCH_MAX_DEG)
        )
        self._log_posture_command()

    def _print_control_status(self):
        super()._print_control_status()
        print(
            f"Trunk pitch: pelvis {self._pelvis_pitch_target_deg:+.1f} deg "
            f"[0, {self.PELVIS_PITCH_MAX_DEG:.0f}], waist {self._waist_pitch_target_deg:+.1f} deg "
            f"[0, {self.WAIST_PITCH_MAX_DEG:.0f}]   💡 T/Y (pelvis), U/J (waist), P (upright)"
        )

    def _log_posture_command(self):
        self.logger.info(
            colored(
                f"Posture command: pelvis {self._pelvis_pitch_target_deg:.1f} deg "
                f"[0, {self.PELVIS_PITCH_MAX_DEG:.0f}], waist "
                f"{self._waist_pitch_target_deg:.1f} deg [0, {self.WAIST_PITCH_MAX_DEG:.0f}]",
                "cyan",
            )
        )

    # ====================================================================
    # Lifecycle: a new run starts upright
    # ====================================================================

    def _handle_start_policy(self):
        super()._handle_start_policy()
        self._init_posture_command_state()

    def _handle_stop_policy(self):
        super()._handle_stop_policy()
        self._init_posture_command_state()

    # ====================================================================
    # Inference template hook
    # ====================================================================

    def _post_tick_hook(self):
        """Slew the commanded pitches toward the keyed targets at the training rate."""
        super()._post_tick_hook()
        max_delta = self.POSTURE_RATE_DEG_S * getattr(self, "dt", 0.02)
        pelvis = _toward(self._pelvis_pitch_command_deg, self._pelvis_pitch_target_deg, max_delta)
        waist_target = self._pelvis_pitch_target_deg + self._waist_pitch_target_deg
        torso = _toward(self._torso_pitch_command_deg, waist_target, max_delta)
        self._pelvis_pitch_command_deg = pelvis
        self._torso_pitch_command_deg = torso


def _toward(current: float, target: float, max_delta: float) -> float:
    """``current`` moved toward ``target`` by at most ``max_delta``."""
    return float(current + np.clip(target - current, -max_delta, max_delta))
