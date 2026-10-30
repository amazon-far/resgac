#!/usr/bin/env python3
"""Compare sim2sim runs side by side, one table per scenario.

    python sim2sim/compare.py sim2sim_runs/my_study
    python sim2sim/compare.py runA runB runC --out comparison.md

Arguments are run folders or folders containing run folders. Columns are the
runs (labelled by --tag if one was used, else by model file), rows are the
metrics from each run's summary.json. Standard library only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def find_runs(paths: list[Path]) -> list[Path]:
    runs = []
    for path in paths:
        if (path / "summary.json").exists():
            runs.append(path)
        else:
            runs.extend(sorted(p.parent for p in path.glob("*/summary.json") if not p.parent.is_symlink()))
    return runs


def label(summary: dict, run: Path) -> str:
    argv = json.loads((run / "config.json").read_text()).get("argv", [])
    if "--tag" in argv:
        return argv[argv.index("--tag") + 1]
    return Path(summary["model"]).stem


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def metric_rows(s: dict) -> dict[str, str]:
    rows = {
        "verdict": s["verdict"] + (f" ({'; '.join(s['reasons'])})" if s["reasons"] else ""),
        "fell (s after policy start)": fmt(s["fall_after_policy_start_s"]) if s["fell"] else "no",
    }
    ee = s.get("ee_error") or {}
    for side in ("left", "right"):
        pos, rot = ee.get(f"{side}_pos_mm"), ee.get(f"{side}_rot_deg")
        rows[f"EE {side} pos mm mean / p95"] = f"{fmt(pos['mean'])} / {fmt(pos['p95'])}" if pos else "-"
        rows[f"EE {side} rot deg mean / p95"] = f"{fmt(rot['mean'])} / {fmt(rot['p95'])}" if rot else "-"
    plot = s.get("eef_error_plot") or {}
    for side in ("left", "right"):
        o, ss = plot.get(f"{side}_overall"), plot.get(f"{side}_steady_state")
        if o:
            rows[f"eef_error_plot {side}: overall pos mean/RMSE mm, rot mean deg"] = (
                f"{o['pos_mean_mm']:.1f} / {o['pos_rmse_mm']:.1f}, {o['rot_mean_deg']:.2f}"
            )
        if ss:
            rows[f"eef_error_plot {side}: steady-state pos mean/RMSE mm, rot mean deg"] = (
                f"{ss['pos_mean_mm']:.1f} / {ss['pos_rmse_mm']:.1f}, {ss['rot_mean_deg']:.2f} ({ss['segments']} seg)"
            )
    for side, r in (s.get("step_response") or {}).items():

        def med(key, unit, digits=2):
            v = r.get(key)
            if not v:
                return "-"
            never = f", never {v['never_reached']}" if v["never_reached"] else ""
            return f"{v['median']:.{digits}f}{unit} (max {v['max']:.{digits}f}{never})"

        rows[f"step {side}: rise / settle / overshoot"] = (
            f"{med('rise_s', 's')} / {med('settle_s', 's')} / {med('overshoot_pct', '%', 1)}"
        )
        rows[f"step {side}: steady-state pos / rot"] = f"{med('steady_mm', 'mm', 1)} / {med('steady_deg', 'deg', 1)}"
        rows[f"step {side}: rotation rise"] = med("rot_rise_s", "s")
    for p in s["phases"]:
        name = p["label"]
        parts = []
        for axis in ("vx", "vy", "wz"):
            cmd = p.get(f"{axis}_cmd")
            if cmd is not None and abs(cmd) > 1e-3:
                parts.append(f"{axis} {fmt(p.get(f'{axis}_actual'), 2)}/{fmt(cmd, 2)}")
        detail = [
            *parts,
            f"travel {fmt(p.get('xy_travel_m'), 2)} m",
            f"yaw {fmt(p.get('yaw_change_deg'))} deg",
            f"tilt<= {fmt(p.get('tilt_max_deg'))} deg",
        ]
        ee_l, ee_r = p.get("ee_left_pos_mm"), p.get("ee_right_pos_mm")
        if ee_l and ee_r:
            detail.append(f"EE L/R {fmt(ee_l['mean'])}/{fmt(ee_r['mean'])} mm")
        key = f"phase: {name}"
        while key in rows:  # repeated labels (e.g. several "stop" phases)
            key += "'"
        rows[key] = ", ".join(detail)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, help="also write the tables to this markdown file")
    args = parser.parse_args()

    by_scenario: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for run in find_runs(args.paths):
        summary = json.loads((run / "summary.json").read_text())
        by_scenario[summary["scenario"]].append((label(summary, run), summary))

    lines = []
    for scenario, entries in by_scenario.items():
        tables = [(name, metric_rows(s)) for name, s in entries]
        keys = list(dict.fromkeys(k for _, rows in tables for k in rows))
        lines += [f"## {scenario}", "", "| | " + " | ".join(name for name, _ in tables) + " |"]
        lines.append("|---|" + "---|" * len(tables))
        for key in keys:
            lines.append(f"| {key} | " + " | ".join(rows.get(key, "-") for _, rows in tables) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
