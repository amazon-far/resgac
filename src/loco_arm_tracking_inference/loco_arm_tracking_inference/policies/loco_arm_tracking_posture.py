"""v19 Loco-Arm Tracking Policy: ACC + height + trunk posture command (GAC).

v19 (training recipe ``v19``, experiment
``g1-loco-arm-tracking-posture-fast-sac-sym``) is the deployed v16 layout plus
two posture-command terms, still a flat single-step observation:

    v16 terms ... | last_residual_policy_action(29) | pelvis_gravity_command(3) |
    prev_prev_action(29) | projected_gravity(3) | sin_phase(2) |
    torso_gravity_command(3)

Per-step dim: 198 + 3 + 3 = 204 (alphabetical term order, as in training).
The posture commands are held upright, the training default.

Policy type: ``loco_arm_tracking_posture``
"""

import numpy as np

from holosoma_inference.config.config_types.inference import InferenceConfig

from .loco_arm_tracking_acc_height import LocoArmTrackingACCHeightPolicy
from .mixins import PostureCommandMixin

# Offset of pelvis_gravity_command in the v19 vector = end of last_action in
# the v16 vector: 18+3+1+1+2+14+2+29+29+12+18+6+29.
_PELVIS_GRAVITY_OFFSET = 164
_V16_OBS_DIM = 198
V19_OBS_DIM = 204


class LocoArmTrackingPostureACCHeightPolicy(PostureCommandMixin, LocoArmTrackingACCHeightPolicy):
    """v16 ACC+height loco-arm tracking plus the v19 trunk posture commands."""

    _policy_label = "ACC+Height+Posture loco arm tracking (v19)"

    def _pre_super_init(self, config: InferenceConfig):
        super()._pre_super_init(config)
        self._init_posture_command_state()

    def _setup_policy_extra(self, meta: dict):
        super()._setup_policy_extra(meta)
        obs_dim = self.onnx_policy_session.get_inputs()[0].shape[1]
        if obs_dim != V19_OBS_DIM:
            raise ValueError(
                f"{self._policy_label} expects a {V19_OBS_DIM}-D actor_obs, but the ONNX model takes "
                f"{obs_dim}. Use the preset that matches the model."
            )

    def _build_observation(self, robot_state_data, base_arm_actions):
        v16_obs = super()._build_observation(robot_state_data, base_arm_actions).reshape(-1)
        assert v16_obs.shape[0] == _V16_OBS_DIM
        pelvis_gravity, torso_gravity = self._posture_gravity_commands()
        obs = np.concatenate(
            [
                v16_obs[:_PELVIS_GRAVITY_OFFSET],
                pelvis_gravity,  # pelvis_gravity_command (3)
                v16_obs[_PELVIS_GRAVITY_OFFSET:],  # prev_prev_action, projected_gravity, sin_phase
                torso_gravity,  # torso_gravity_command (3)
            ]
        )
        return obs.reshape(1, -1)
