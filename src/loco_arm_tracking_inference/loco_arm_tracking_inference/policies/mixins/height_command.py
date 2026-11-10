"""Height command mixin for ``*_acc_height`` policies.

Adds a base-height command (default 0.73 m, bounded [0.57, 0.78]) adjusted
at runtime with z/c keyboard input. The current command is stored in
``self._target_base_height`` for the host class to splice into its
observation vector.
"""

from __future__ import annotations

from termcolor import colored


_HEIGHT_MIN = 0.57
_HEIGHT_MAX = 0.78
_HEIGHT_DEFAULT = 0.73
_HEIGHT_STEP = 0.01


class HeightCommandMixin:
    """z/c keyboard handler for adjusting `_target_base_height`."""

    HEIGHT_MIN = _HEIGHT_MIN
    HEIGHT_MAX = _HEIGHT_MAX
    HEIGHT_DEFAULT = _HEIGHT_DEFAULT
    HEIGHT_STEP = _HEIGHT_STEP

    def _init_height_command_state(self):
        """Initialise mixin state. Call from `_pre_super_init`."""
        self._target_base_height = self.HEIGHT_DEFAULT

    def handle_keyboard_button(self, keycode):
        """Intercept z/c for height adjustment; delegate the rest."""
        if keycode == "z":
            self._target_base_height = min(
                self._target_base_height + self.HEIGHT_STEP, self.HEIGHT_MAX
            )
            self._log_height_command()
        elif keycode == "c":
            self._target_base_height = max(
                self._target_base_height - self.HEIGHT_STEP, self.HEIGHT_MIN
            )
            self._log_height_command()
        else:
            super().handle_keyboard_button(keycode)

    def _print_control_status(self):
        super()._print_control_status()
        print(
            f"Base height: {self._target_base_height:.3f} m "
            f"[{self.HEIGHT_MIN:.2f}, {self.HEIGHT_MAX:.2f}]   💡 Z/C (raise/lower)"
        )

    def _log_height_command(self):
        self.logger.info(
            colored(
                f"Height command: {self._target_base_height:.3f}m "
                f"[{self.HEIGHT_MIN:.2f}, {self.HEIGHT_MAX:.2f}]",
                "cyan",
            )
        )

    # ====================================================================
    # Inference template hook
    # ====================================================================

    def _post_tick_hook(self):
        """Advance height command state after super tick hooks."""
        super()._post_tick_hook()
