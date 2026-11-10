"""Trunk posture commands (v19 and later): commanded pelvis / torso gravity direction.

Training (holosoma ``ArmTrackingCommand._write_posture_gravity``) commands
a forward pitch for the pelvis and the torso and gives the actor the gravity
direction each pitch implies, in that body's frame:

    gravity_command(theta) = (sin(theta), 0, -cos(theta))

Upright (theta = 0) is (0, 0, -1), which is also the training default and the
value used here unless a pitch is set. The torso pitch is absolute (training
samples it as pelvis pitch + waist pitch).
"""

import numpy as np


class PostureCommandMixin:
    """Holds the commanded pelvis / torso pitch and builds the gravity-command terms."""

    def _init_posture_command_state(self):
        """Initialise mixin state (upright). Call from ``_pre_super_init``."""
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
