"""Every observation term of a symmetric config must have a mirror function.

A missing mirror is not caught by any config check: it surfaces as an
AttributeError inside the training loop, on the first augmented batch, after
the simulator has started. Both actor and critic groups are mirrored whenever
symmetry is on, so both are checked here.

"""

import pytest

from holosoma.agents.modules.augmentation_utils import SymmetryUtils
from holosoma.config_values.experiment import DEFAULTS

SYMMETRIC_CONFIGS = [
    "g1_loco_arm_tracking_posture_fast_sac_sym",
    "g1_loco_arm_tracking_posture_rawhist_fast_sac_sym",
]


@pytest.mark.parametrize("config_name", SYMMETRIC_CONFIGS)
def test_every_term_has_a_mirror(config_name):
    cfg = DEFAULTS[config_name]
    missing = []
    for group_name, group in cfg.observation.groups.items():
        for term_name, term in group.terms.items():
            if not term.enabled:
                continue
            if not hasattr(SymmetryUtils, f"mirror_obs_{term_name}"):
                missing.append(f"{group_name}.{term_name}")
    assert not missing, (
        f"{config_name} has terms with no mirror_obs_* function: {sorted(missing)}. "
        "Training with symmetry on would fail on the first augmented batch."
    )
