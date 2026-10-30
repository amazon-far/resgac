"""Each recipe must resolve to exactly the config in its snapshot.

tools/snapshots/<recipe>.txt is the flat dump of every phase's resolved
ExperimentConfig (tools/dump_resolved_config.py). A recipe that resolves
differently fails here, whether the change was meant or not.

Regenerate a snapshot ONLY when a recipe is meant to change, and say so in the
commit: an intentional change and an accidental one look identical here.
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SNAPSHOTS = REPO / "tools" / "snapshots"
sys.path.insert(0, str(REPO / "tools"))


@pytest.mark.parametrize("name", ["v19", "v19_fixed"])
def test_recipe_matches_snapshot(name):
    from dump_resolved_config import dump_recipe

    expected = (SNAPSHOTS / f"{name}.txt").read_text()
    actual = dump_recipe(name, f"lm_gac_final_{name}_s2")
    if actual != expected:
        diff = [
            f"{'want' if e != a else '':>4} {e}\n     got {a}"
            for e, a in zip(expected.splitlines(), actual.splitlines())
            if e != a
        ][:10]
        pytest.fail(f"{name} drifted from its snapshot:\n" + "\n".join(diff))
