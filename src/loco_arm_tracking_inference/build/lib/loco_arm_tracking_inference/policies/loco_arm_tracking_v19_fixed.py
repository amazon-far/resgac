"""v19_fixed Loco-Arm Tracking Policy: v19 with the raw a_{T-1} / a_{T-2} history.

v19_fixed (training recipe ``v19_fixed``, experiment
``g1-loco-arm-tracking-posture-rawhist-fast-sac-sym``) is v19 with one
observation change, supplied by ``RawActionHistoryMixin``:

* ``last_residual_policy_action`` (a_{T-1}, arms clipped and scaled) and
  ``prev_prev_action`` (a_{T-3} in training, a_{T-2} in v19's deployment) are
  replaced by the raw policy actions a_{T-1} / a_{T-2} (``last_raw_action`` /
  ``prev_raw_action``).

No gravity compensation: the GAC command is still observed as
``controller_arm_joint_command`` and the arm target has no g/Kp offset.

The new names sort into the same places as the old ones, so the layout is
v19's, 204-D (alphabetical term order, as in training):
    arm_command(18) | base_ang_vel(3) | base_height_command(1) |
    command_ang_vel(1) | command_lin_vel(2) | controller_arm_joint_command(14) |
    cos_phase(2) | dof_pos_relative(29) | dof_vel(29) | ee_body_twist(12) |
    ee_error_pose(18) | ee_error_pose_tanh(6) | last_raw_action(29) |
    pelvis_gravity_command(3) | prev_raw_action(29) | projected_gravity(3) |
    sin_phase(2) | torso_gravity_command(3)

Policy type: ``loco_arm_tracking_v19_fixed``
"""

import json

from holosoma_inference.config.config_types.inference import InferenceConfig

from .loco_arm_tracking_posture import LocoArmTrackingPostureACCHeightPolicy
from .mixins import RawActionHistoryMixin

V19_FIXED_ACTOR_TERMS = (
    "arm_command", "base_ang_vel", "base_height_command", "command_ang_vel", "command_lin_vel",
    "controller_arm_joint_command", "cos_phase", "dof_pos_relative", "dof_vel", "ee_body_twist",
    "ee_error_pose", "ee_error_pose_tanh", "last_raw_action", "pelvis_gravity_command",
    "prev_raw_action", "projected_gravity", "sin_phase", "torso_gravity_command",
)

# Where v19 puts last_action and prev_prev_action; the raw pair takes their places.
_LAST_RAW_ACTION = slice(135, 164)
_PREV_RAW_ACTION = slice(167, 196)


class LocoArmTrackingV19FixedPolicy(RawActionHistoryMixin, LocoArmTrackingPostureACCHeightPolicy):
    """v19 posture loco-arm tracking with the raw action history (v19_fixed)."""

    _policy_label = "v19_fixed loco arm tracking (raw action history)"

    def _pre_super_init(self, config: InferenceConfig):
        super()._pre_super_init(config)
        self._init_raw_action_history()

    def _setup_policy_extra(self, meta: dict):
        super()._setup_policy_extra(meta)  # v19's 204-D check
        experiment = json.loads(meta.get("experiment_config", "{}"))
        terms = sorted(experiment.get("observation", {}).get("groups", {}).get("actor_obs", {}).get("terms", {}))
        if tuple(terms) != V19_FIXED_ACTOR_TERMS:
            raise ValueError(
                f"{self._policy_label}: the ONNX model's actor terms are {terms}, not v19_fixed's. "
                "Use the preset that matches the model."
            )
        controller_kwargs = (
            experiment.get("action", {}).get("terms", {}).get("loco_arm_residual", {})
            .get("params", {}).get("controller_kwargs", {})
        )
        if controller_kwargs.get("gravity_target_offset"):
            raise ValueError(f"{self._policy_label}: the ONNX model was trained with a gravity target offset, which v19_fixed does not use.")

    def _build_observation(self, robot_state_data, base_arm_actions):
        obs = super()._build_observation(robot_state_data, base_arm_actions).reshape(-1).copy()
        last_raw, prev_raw = self._raw_action_history()
        obs[_LAST_RAW_ACTION] = last_raw  # last_raw_action (29), a_{T-1}
        obs[_PREV_RAW_ACTION] = prev_raw  # prev_raw_action (29), a_{T-2}
        return obs.reshape(1, -1)
