#!/usr/bin/env python3
"""Compare policies with and without wrist pushes (``hsmujoco`` env).

    python sim2sim/plot_force_comparison.py --baseline sim2sim_runs/<baseline> --force sim2sim_runs/<force> \\
        --out sim2sim_runs/<force>/comparison

Pairs each force run (``<task>_force_v1``) with the baseline run of the same
task (``<task>_v1``) and the same ``--tag``, then writes into ``--out``:

    <task>.png        time series aligned on the task start ('m'): EE error
                      (arm tasks) or commanded vs achieved velocity (walking),
                      pelvis drift and yaw, push windows shaded
    summary.png       per task and policy: no-force vs force bars
    summary.md        the same numbers, with force / no-force ratios
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

COLORS = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange"]


def runs_by_key(folder: Path, force: bool) -> dict[tuple[str, str], Path]:
    """Runs keyed by (task without '_force', tag); force=True keeps only the force runs, False the others."""
    out = {}
    for summary in sorted(folder.glob("*/summary.json")):
        run = summary.parent
        # Skip `latest` (a link to a run already listed) and output folders; other
        # links are kept, so a study can be assembled from runs in other folders.
        if run.name == "latest" or not (run / "config.json").exists():
            continue
        cfg = json.loads((run / "config.json").read_text())
        if ("_force" in cfg["scenario"]["name"]) != force:
            continue
        argv = cfg.get("argv", [])
        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else Path(cfg["files"]["model"]).stem
        out[(cfg["scenario"]["name"].replace("_force", ""), tag)] = run
    return out


def load(run_dir: Path) -> dict:
    run = an.load_run(run_dir)
    sig = an.truth_signals(run)
    ee = an.ee_errors(run)
    t0 = an.first_event(run["events"], "key", src="inference", key="m")["t"]
    stopped = an.first_event(run["events"], "stopped", src="inference")
    t1 = stopped["t"] if stopped else sig["t"][-1]
    sel = (sig["t"] >= t0) & (sig["t"] <= t1)
    xy0 = sig["xy"][sel][0]
    yaw0 = sig["yaw"][sel][0]
    out = {
        "run": run,
        "t": sig["t"][sel] - t0,
        "drift": np.linalg.norm(sig["xy"][sel] - xy0, axis=1),
        "yaw": np.degrees(sig["yaw"][sel] - yaw0),
        "sig": {k: v[sel] for k, v in sig.items()},
        "t_wall": sig["t"][sel],
    }
    pushes: list[tuple[float, float, str]] = []
    out["pushes"] = pushes
    if ee is not None:
        e_sel = (ee["t"] >= t0) & (ee["t"] <= t1)
        out["ee_t"] = ee["t"][e_sel] - t0
        out["ee_left"] = ee["left_pos_mm"][e_sel]
        out["ee_right"] = ee["right_pos_mm"][e_sel]
    starts = [e for e in run["events"] if e["event"] == "push_started" and e.get("body") == "left"]
    ends = [e for e in run["events"] if e["event"] == "push_ended" and e.get("body") == "left"]
    for i, s in enumerate(starts):
        end = ends[i]["t"] if i < len(ends) else s["t"] + float(s["duration"])
        pushes.append((s["t"] - t0, end - t0, an._direction_label(s["force"])))
    return out


def metrics(d: dict, task: str) -> dict[str, float | None]:
    m: dict[str, float | None] = {
        "pelvis drift max m": float(d["drift"].max()),
        "|yaw| max deg": float(np.abs(d["yaw"]).max()),
        "tilt max deg": float(d["sig"]["tilt"].max()),
        "foot lift-offs": float(
            np.sum((d["sig"]["grf"][1:] < an.LIFTOFF_GRF_N) & (d["sig"]["grf"][:-1] >= an.LIFTOFF_GRF_N))
        ),
    }
    if "ee_left" in d:
        m["EE L mean mm"] = float(d["ee_left"].mean())
        m["EE R mean mm"] = float(d["ee_right"].mean())
        m["EE p95 mm"] = float(np.percentile(np.concatenate([d["ee_left"], d["ee_right"]]), 95))
    if task.startswith("walk"):
        for axis in ("vx", "vy", "wz"):
            cmd = an.command_at(d["run"], axis, d["t_wall"])
            m[f"{axis} RMSE"] = an.rmse(d["sig"][axis], cmd)
    return m


def shade_pushes(axes, pushes) -> None:
    for t0, t1, label in pushes:
        for ax in axes:
            ax.axvspan(t0, t1, color="0.88", zorder=0)
        axes[0].annotate(label, ((t0 + t1) / 2, 1.01), xycoords=("data", "axes fraction"), ha="center", fontsize=8)


def plot_task(task: str, curves: dict[str, dict], out: Path) -> None:
    pushes: list[tuple[float, float, str]] = next((d["pushes"] for d in curves.values() if d["pushes"]), [])
    walk = task.startswith("walk")
    panels = (["vx", "vy", "wz", "ee"] if walk else ["ee_left", "ee_right"]) + ["drift", "yaw"]
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 2.6 * len(panels)), sharex=True)
    policies = sorted({name.split(" ")[0] for name in curves})
    for name, d in curves.items():
        policy, condition = name.split(" ", 1)
        color = COLORS[policies.index(policy) % len(COLORS)]
        style = dict(color=color, lw=1.4 if condition == "force" else 1.0, ls="-" if condition == "force" else "--")
        for ax, panel in zip(axes, panels):
            if panel in ("vx", "vy", "wz"):
                ax.plot(d["t"], d["sig"][panel], label=name, **style)
            elif panel == "ee" and "ee_left" in d:
                ax.plot(d["ee_t"], (d["ee_left"] + d["ee_right"]) / 2, label=name, **style)
            elif panel in ("ee_left", "ee_right") and panel in d:
                ax.plot(d["ee_t"], d[panel], label=name, **style)
            elif panel == "drift":
                ax.plot(d["t"], d["drift"], label=name, **style)
            elif panel == "yaw":
                ax.plot(d["t"], d["yaw"], label=name, **style)
    if walk:
        any_run = next(iter(curves.values()))
        for ax, axis in zip(axes[:3], ("vx", "vy", "wz")):
            ax.step(
                any_run["t"],
                an.command_at(any_run["run"], axis, any_run["t_wall"]),
                where="post",
                color="k",
                lw=1,
                label="command",
            )
    labels = {
        "vx": "vx [m/s] (heading)", "vy": "vy [m/s] (heading)", "wz": "yaw rate [rad/s]", "ee": "EE error L/R mean [mm]",
        "ee_left": "left EE error [mm]", "ee_right": "right EE error [mm]", "drift": "pelvis drift [m]", "yaw": "yaw change [deg]",
    }  # fmt: skip
    for ax, panel in zip(axes, panels):
        ax.set_ylabel(labels[panel])
        ax.grid(alpha=0.3)
    shade_pushes(list(axes), pushes)
    axes[0].legend(loc="upper left", fontsize=8, ncol=3)
    axes[-1].set_xlabel("time since task start [s]   (shaded: 10 N pushes on both wrists, world frame)")
    fig.suptitle(f"{task}: dashed = no force, solid = stepped wrist pushes", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=85)
    plt.close(fig)


SUMMARY_GROUPS = (
    ("EE error [mm]", ("EE L mean mm", "EE R mean mm", "EE p95 mm")),
    ("pelvis drift max [m]", ("pelvis drift max m",)),
    ("|yaw| max [deg]", ("|yaw| max deg",)),
    ("tilt max [deg]", ("tilt max deg",)),
    ("foot lift-offs (steps)", ("foot lift-offs",)),
    ("velocity RMSE", ("vx RMSE", "vy RMSE", "wz RMSE")),
)


def plot_summary(table: dict, out: Path) -> None:
    """One row per task, one panel per metric group; bars: each policy without / with force."""
    tasks = list(table)
    fig, axes = plt.subplots(len(tasks), len(SUMMARY_GROUPS), figsize=(4.2 * len(SUMMARY_GROUPS), 3.2 * len(tasks)))
    axes = np.atleast_2d(axes)
    for row, task in zip(axes, tasks):
        policies = list(table[task])
        width = 0.8 / (2 * len(policies))
        for ax, (title, group) in zip(row, SUMMARY_GROUPS):
            keys = [k for k in group if k in table[task][policies[0]]["force"]]
            if not keys:
                ax.set_visible(False)
                continue
            for p_i, policy in enumerate(policies):
                for c_i, condition in enumerate(("base", "force")):
                    values = [table[task][policy][condition].get(k, np.nan) for k in keys]
                    x = np.arange(len(keys)) + (2 * p_i + c_i - len(policies) + 0.5) * width
                    label = f"{policy} {'no force' if condition == 'base' else 'force'}"
                    ax.bar(x, values, width, color=COLORS[p_i % len(COLORS)], alpha=0.4 if condition == "base" else 0.95, label=label)
            ax.set_xticks(np.arange(len(keys)))
            ax.set_xticklabels([k.replace(" mm", "").replace(" RMSE", "") for k in keys], fontsize=8)
            ax.set_title(f"{task}: {title}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
        row[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=85)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="folder with the no-force runs (may equal --force)"
    )
    parser.add_argument("--force", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base_runs, force_runs = runs_by_key(args.baseline, force=False), runs_by_key(args.force, force=True)
    table: dict = {}
    md = ["# Wrist pushes vs no force", ""]
    for (task, tag), force_dir in sorted(force_runs.items()):
        base_dir = base_runs.get((task, tag))
        if base_dir is None:
            print(f"no baseline run for {task} / {tag}; skipped")
            continue
        base, force = load(base_dir), load(force_dir)
        table.setdefault(task, {})[tag] = {"base": metrics(base, task), "force": metrics(force, task)}
        table[task].setdefault("_curves", {})
        table[task]["_curves"][f"{tag} no-force"] = base
        table[task]["_curves"][f"{tag} force"] = force
    for task, entries in table.items():
        curves = entries.pop("_curves")
        plot_task(task, curves, args.out / f"{task}.png")
        md += [
            f"## {task}",
            "",
            "| metric | " + " | ".join(f"{p} no force | {p} force | {p} ratio" for p in entries) + " |",
        ]
        md.append("|---|" + "---|---|---|" * len(entries))
        for key in next(iter(entries.values()))["force"]:
            cells = []
            for policy in entries.values():
                b, f = policy["base"].get(key), policy["force"].get(key)
                ratio = f / b if b and f is not None and abs(b) > 1e-9 else None
                cells += [an._fmt(b, 3), an._fmt(f, 3), f"{ratio:.2f}x" if ratio else "-"]
            md.append(f"| {key} | " + " | ".join(cells) + " |")
        md.append("")
    plot_summary(table, args.out / "summary.png")
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    (args.out / "summary.json").write_text(json.dumps(table, indent=2))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
