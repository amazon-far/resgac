"""Inference for the G1 loco-arm tracking policies, built on holosoma_inference.

Run a trained policy (sim-to-sim or the real robot) with::

    python -m loco_arm_tracking_inference.run_policy \
        inference:g1-29dof-loco-arm-tracking-v19-fixed-ground-heading-angj \
        --task.model-path <model.onnx> --task.ref-motion-path <motion.npz>

The presets are also registered as ``holosoma.config.inference`` entry points.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
