#!/usr/bin/env python3
"""Run a loco-arm tracking policy (sim-to-sim or the real robot).

    python -m loco_arm_tracking_inference.run_policy \
        inference:g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj \
        --task.model-path model.onnx \
        --task.ref-motion-path loco_arm_tracking_inference/motions/arm_tracking_ref_ground_heading.npz

The policy class is chosen by ``task.policy_type``; the presets are this
package's plus holosoma_inference's own.
"""

from __future__ import annotations

import signal
import sys
import traceback
from typing import Annotated

import tyro
from loguru import logger

from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_values.inference import DEFAULTS as CORE_DEFAULTS
from holosoma_inference.config.utils import TYRO_CONFIG
from holosoma_inference.utils.misc import restore_terminal_settings

from loco_arm_tracking_inference.config_values.inference import DEFAULTS
from loco_arm_tracking_inference.policies import (
    LocoArmTrackingPostureACCHeightPolicy,
    LocoArmTrackingV19FixedPolicy,
)

_POLICY_TYPES = {
    "loco_arm_tracking_posture": LocoArmTrackingPostureACCHeightPolicy,
    "loco_arm_tracking_v19_fixed": LocoArmTrackingV19FixedPolicy,
}


def _policy_class(config: InferenceConfig):
    policy_type = getattr(config.task, "policy_type", "")
    if policy_type not in _POLICY_TYPES:
        raise ValueError(f"Unknown task.policy_type {policy_type!r}; expected one of {sorted(_POLICY_TYPES)}")
    return _POLICY_TYPES[policy_type]


def _annotated_config():
    presets = {**CORE_DEFAULTS, **DEFAULTS}
    return Annotated[
        InferenceConfig,
        tyro.conf.arg(
            constructor=tyro.extras.subcommand_type_from_defaults({f"inference:{k}": v for k, v in presets.items()})
        ),
    ]


def run_policy(config: InferenceConfig):
    logger.info(f"Robot: {config.robot.robot_type} | RL rate: {config.task.rl_rate} Hz")
    logger.info(f"Model path: {config.task.model_path}")
    try:
        policy_class = _policy_class(config)
        logger.info(f"Using {policy_class.__name__}")
        policy = policy_class(config=config)

        # Ctrl+C stops the policy first, which saves the eval log if enabled.
        def _on_sigint(sig, frame):
            logger.info("Ctrl+C received, stopping the policy...")
            policy._handle_stop_policy()
            restore_terminal_settings()
            sys.exit(0)

        signal.signal(signal.SIGINT, _on_sigint)
        policy.run()
    except Exception as e:
        logger.error(f"Error running policy: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        restore_terminal_settings()


def main():
    run_policy(tyro.cli(_annotated_config(), config=TYRO_CONFIG))


if __name__ == "__main__":
    main()
