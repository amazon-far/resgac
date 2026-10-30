"""Dump the fully resolved per-phase config of a recipe.

Writes a flat, sorted, human-diffable dump of the ExperimentConfig each phase
would train with, plus the phase's iteration count, early-stop and schedule
entries. tests/test_recipe_snapshots.py compares it with tools/snapshots/, so an
unintended change to what a recipe trains shows up as a diff.

Usage
-----
    python tools/dump_resolved_config.py OUT.txt v19_fixed [RUN_NAME]
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any


def _leaf(v: Any) -> str:
    if callable(v) and hasattr(v, "__qualname__"):
        return f"<callable {getattr(v, '__module__', '?')}:{v.__qualname__}>"
    if isinstance(v, float):
        return repr(round(v, 12))
    return repr(v)


def flatten(obj: Any, prefix: str = "", out: dict[str, str] | None = None) -> dict[str, str]:
    """Flatten a config tree to {dot.path: repr}. Order-independent by construction."""
    out = {} if out is None else out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            flatten(getattr(obj, f.name), f"{prefix}.{f.name}" if prefix else f.name, out)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            flatten(obj[k], f"{prefix}[{k}]", out)
    elif isinstance(obj, (list, tuple)) and any(
        dataclasses.is_dataclass(x) or isinstance(x, (dict, list, tuple)) for x in obj
    ):
        for i, x in enumerate(obj):
            flatten(x, f"{prefix}[{i}]", out)
    else:
        out[prefix] = _leaf(obj)
    return out


def dump_recipe(name: str, run_name: str) -> str:
    """The flat, sorted dump of every phase's resolved config for recipe ``name``."""
    from holosoma.recipes import catalog
    from holosoma.train_recipe import base_args_for
    from holosoma.training_pipeline_renew import build_renew_config_for_phase

    recipe = catalog.get(name)
    base_args = base_args_for(
        recipe, seed=87, run_name=run_name
    )
    lines: list[str] = []
    for i, phase in enumerate(recipe.resolve()):
        cfg = build_renew_config_for_phase(base_args, phase, i)
        lines.append(f"===== PHASE {i}: {phase.name}")
        lines.append(f"  phase.num_iterations = {phase.num_iterations}")
        for f in ("early_stop", "sigma_schedule"):
            meta = getattr(phase, f, None)
            if meta is not None:
                for k, v in sorted(flatten(meta, f).items()):
                    lines.append(f"  phase.{k} = {v}")
        for k, v in sorted(flatten(cfg).items()):
            lines.append(f"  {k} = {v}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    out_path, name = Path(sys.argv[1]), sys.argv[2]
    run_name = sys.argv[3] if len(sys.argv) > 3 else f"lm_gac_final_{name}_s2"
    out_path.write_text(dump_recipe(name, run_name))
    print(f"wrote {out_path}")
