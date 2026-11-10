"""Locomotion command mixin for loco-arm-tracking policies.

Centralises the velocity-command + phase-clock + key/joystick handling that
was duplicated across loco_arm_tracking{,_acc,_acc_height,_baseline}.

The mixin assumes the host class provides (via base classes):
    self.phase, self.phase_dt    (gait clock state, set up in BasePolicy)
    self.lin_vel_command, self.ang_vel_command   (BasePolicy)
    self._handle_start_motion_clip()             (WholeBodyTrackingPolicy)
    self.logger                                  (BasePolicy)
    super()._print_control_status()              (BasePolicy)

Standing-phase value is `np.pi` (matching BasePolicy._update_phase).
"""

from __future__ import annotations

import numpy as np
from termcolor import colored


class LocomotionMixin:
    """Velocity command + phase clock + WASD/QE/Z key handling."""

    def _init_locomotion_state(self):
        """Initialise mixin state. Call from `_pre_super_init`."""
        self.is_standing = False

    # ====================================================================
    # Phase clock
    # ====================================================================

    def _update_phase(self):
        """Handle standing/moving transitions for gait phase.

        Phase advancement is handled by the base policy's update_phase_time()
        called from the main loop. This method only manages the standing/walking
        state transitions:
        - When velocity commands are near zero: freeze phase at π (standing)
        - On transition from standing to moving: reset phase to [0, π]
        """
        lin_norm = np.linalg.norm(self.lin_vel_command[0])
        ang_norm = np.abs(self.ang_vel_command[0, 0])

        if lin_norm < 0.01 and ang_norm < 0.01:
            self.phase[0, :] = np.pi * np.ones(2)
            self.is_standing = True
        elif self.is_standing:
            self.phase = np.array([[0.0, np.pi]])
            self.is_standing = False

    # ====================================================================
    # Keyboard / Joystick handlers
    # ====================================================================

    def handle_keyboard_button(self, keycode):
        """Handle W/A/S/D/Q/E velocity commands, X to zero them, M for motion clip."""
        if keycode in ("w", "a", "s", "d"):
            self._handle_velocity_control(keycode)
        elif keycode in ("q", "e"):
            self._handle_angular_velocity_control(keycode)
        elif keycode == "x":
            self._handle_zero_velocity()
        elif keycode == "m":
            self._handle_start_motion_clip()
        elif keycode != "s":
            # Skip parent's 's' → motion clip mapping; delegate everything else
            super().handle_keyboard_button(keycode)
        self._print_control_status()

    def handle_joystick_button(self, cur_key):
        """Handle joystick: L2 zeros velocity, rest delegated to parent."""
        if cur_key == "L2":
            self._handle_zero_velocity()
        else:
            super().handle_joystick_button(cur_key)

    def _handle_velocity_control(self, keycode):
        if keycode == "w":
            self.lin_vel_command[0, 0] += 0.1
        elif keycode == "s":
            self.lin_vel_command[0, 0] -= 0.1
        elif keycode == "a":
            self.lin_vel_command[0, 1] += 0.1
        elif keycode == "d":
            self.lin_vel_command[0, 1] -= 0.1

    def _handle_angular_velocity_control(self, keycode):
        if keycode == "q":
            self.ang_vel_command[0, 0] -= 0.1
        elif keycode == "e":
            self.ang_vel_command[0, 0] += 0.1

    def _handle_zero_velocity(self):
        self.lin_vel_command[0, :] = 0.0
        self.ang_vel_command[0, 0] = 0.0
        self.logger.info(colored("Velocities set to zero", "blue"))

    def _print_control_status(self):
        super()._print_control_status()
        lin_vel_x = self.lin_vel_command[0, 0]
        lin_vel_y = self.lin_vel_command[0, 1]
        ang_vel_z = self.ang_vel_command[0, 0]
        print(f"Linear velocity: x={lin_vel_x:+.2f} m/s, y={lin_vel_y:+.2f} m/s")
        print(f"Angular velocity: {ang_vel_z:+.2f} rad/s")
        print("💡 Keys: W/A/S/D (lin) | Q/E (ang) | X (zero) | M (motion clip)")

    # ====================================================================
    # Inference template hook
    # ====================================================================

    def _post_tick_hook(self):
        """Advance the phase clock; print the velocity command when it changes."""
        super()._post_tick_hook()
        self._update_phase()
        cmd = (
            round(float(self.lin_vel_command[0, 0]), 3),
            round(float(self.lin_vel_command[0, 1]), 3),
            round(float(self.ang_vel_command[0, 0]), 3),
        )
        if cmd != getattr(self, "_last_printed_cmd", None):
            self._last_printed_cmd = cmd
            print(f"[cmd] lin_vel=({cmd[0]:+.3f}, {cmd[1]:+.3f}) ang_vel={cmd[2]:+.3f}")
