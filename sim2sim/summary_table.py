#!/usr/bin/env python3
"""One compact table per task: each policy's metrics without force, with force, and the ratio.

    python3 sim2sim/summary_table.py sim2sim_runs/<study>/*/comparison --out sim2sim_runs/<study>/metrics

Reads the ``summary.json`` that ``plot_force_comparison.py`` writes (one or more
of them, e.g. the force-task study and the standing-hold study) and writes
``metrics.md`` plus ``metrics.csv``.

``plot_force_comparison.py``'s own ``summary.md`` is one row per metric and
three columns per policy, which is 13 columns wide for four policies. Here each
row is a policy and each cell is ``no force -> force (ratio)``, so one table
fits on a screen and policies read down the page.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# Metric key -> (column label, decimals). Order is the column order; keys the
# task does not have (velocity RMSE outside walking) are dropped per task.
METRICS = (
    ("EE L mean mm", "EE L [mm]", 1),
    ("EE R mean mm", "EE R [mm]", 1),
    ("EE p95 mm", "EE p95 [mm]", 1),
    ("pelvis drift max m", "drift [m]", 2),
    ("|yaw| max deg", "yaw [deg]", 1),  # label without the pipes, which would split the markdown cell
    ("tilt max deg", "tilt [deg]", 1),
    ("foot lift-offs", "lift-offs", 0),
    ("vx RMSE", "vx RMSE", 3),
    ("vy RMSE", "vy RMSE", 3),
    ("wz RMSE", "wz RMSE", 3),
)
# Reference policies first, so the comparison reads against them.
POLICY_ORDER = ("v19", "v19_fixed")


def policy_key(name: str) -> tuple[int, str]:
    return (POLICY_ORDER.index(name) if name in POLICY_ORDER else len(POLICY_ORDER), name)


def cell(base: float | None, force: float | None, decimals: int) -> str:
    if base is None and force is None:
        return "-"
    fmt = f"{{:.{decimals}f}}"
    left = fmt.format(base) if base is not None else "-"
    right = fmt.format(force) if force is not None else "-"
    if base and force is not None and abs(base) > 1e-9:
        return f"{left} -> {right} ({force / base:.1f}x)"
    return f"{left} -> {right}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparisons", nargs="+", type=Path, help="comparison folders (or summary.json files)")
    parser.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = parser.parse_args()

    tables: dict[str, dict] = {}
    for path in args.comparisons:
        summary = path if path.is_file() else path / "summary.json"
        if not summary.exists():
            print(f"no summary.json in {path}; skipped")
            continue
        for task, policies in json.loads(summary.read_text()).items():
            tables.setdefault(task, {}).update(policies)
    if not tables:
        print("no summaries found")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    md = [
        "# Metrics without and with wrist pushes",
        "",
        "Each cell is `no force -> force (ratio)`. Pushes: 10 N on both wrists in",
        "the world frame, 4 s each along +x, -x, +y, -y and down, 2 s calm between.",
        "",
    ]
    rows: list[dict] = []
    for task in sorted(tables):
        policies = {p: v for p, v in sorted(tables[task].items(), key=lambda kv: policy_key(kv[0]))}
        first = next(iter(policies.values()))
        keys = [m for m in METRICS if m[0] in first["force"] or m[0] in first["base"]]
        md += [f"## {task}", ""]
        md.append("| policy | " + " | ".join(label for _, label, _ in keys) + " |")
        md.append("|---" * (len(keys) + 1) + "|")
        for policy, values in policies.items():
            cells = [cell(values["base"].get(k), values["force"].get(k), d) for k, _, d in keys]
            md.append(f"| {policy} | " + " | ".join(cells) + " |")
            for key, label, _ in keys:
                base, force = values["base"].get(key), values["force"].get(key)
                rows.append({
                    "task": task, "policy": policy, "metric": label,
                    "no_force": base, "force": force,
                    "ratio": (force / base) if base and force is not None and abs(base) > 1e-9 else None,
                })
        md.append("")

    md_path, csv_path = args.out.with_suffix(".md"), args.out.with_suffix(".csv")
    md_path.write_text("\n".join(md) + "\n")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "policy", "metric", "no_force", "force", "ratio"])
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(md))
    print(f"wrote {md_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
