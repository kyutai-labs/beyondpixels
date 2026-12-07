"""Tables for App. H.3's correctness evals: the engine's readouts (check_rolesynth_abilities.py)
next to each arm's (probe_dual_stream_ability_physics.py), mean +- sd over sampling seeds.

    python scripts/summarize_ability_physics.py <log root>/appf3_ability_physics \\
        <log root>/appf3_ability_physics_video [--gt <...>/rolesynth_gt.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STATE = {
    "magnet": ("magnet_cos", "approach_speed", "dist_change"),
    "hover": ("ego_z", "ego_abs_vz"),
}


def ms(values) -> str:
    v = [x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.2f} (1 seed)"
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"


def rolesynth(root: Path, gt: dict | None) -> None:
    files = sorted(root.glob("*/*_rolesynth.json"))
    print("== RoLeSynth held-out windows, state-only: readout on key-held frames")
    for ability, keys in STATE.items():
        print(f"-- {ability}")
        if gt:
            g = gt["abilities"][ability]["summary"]
            print(
                f"  {'engine (held)':22}"
                + "".join(f"{k} {g['held'][k]['mean']:9.2f}   " for k in keys)
            )
            print(
                f"  {'engine (control)':22}"
                + "".join(f"{k} {g['control'][k]['mean']:9.2f}   " for k in keys)
            )
        for f in files:
            r = json.loads(f.read_text())
            e = r["report"].get(ability)
            if not e:
                continue
            label = r["label"]
            print(
                f"  {label + ' GT (same windows)':22}"
                + "".join(f"{k} {e['gt'][k]['mean']:9.2f}   " for k in keys)
            )
            for cond in ("key", "zeroed", "control"):
                print(
                    f"  {label + ' ' + cond:22}"
                    + "".join(
                        f"{k} {ms([s[cond][k]['mean'] for s in e['seeds'].values()]):>16}   "
                        for k in keys
                    )
                )
            print(
                f"  {label + ' corr(key, GT)':22}"
                + "".join(
                    f"{k} {ms([s['per_window_corr_with_gt'][k] for s in e['seeds'].values()]):>16}   "
                    for k in keys
                )
            )
            print(
                f"  {label + ' ball err key/ctrl':22}"
                f"{ms([s['ball_err_key']['mean'] for s in e['seeds'].values()])} / {ms([s['ball_err_control']['mean'] for s in e['seeds'].values()])}"
            )


def video(root: Path) -> None:
    per = defaultdict(list)
    for f in sorted(root.glob("*/*_video*_s*.json")):
        r = json.loads(f.read_text())
        per[r["label"] + (" [video absent]" if "_absent_" in f.name else "")].append(r["report"])
    print(
        "== Rocket Science test clips, joint mode: ability minus no key, paired per clip (near = ball within 1600 uu)"
    )
    for label, reps in per.items():
        print(
            f"-- {label} ({len(reps)} seeds, {reps[0]['n_clips']} clips, {reps[0]['n_near']} near)"
        )
        for ability, keys in STATE.items():
            for scope in ("near", "all"):
                st = [r[f"{ability}_effect"][scope]["states"] for r in reps]
                px = [r[f"{ability}_effect"][scope]["pixels"] for r in reps]
                corr = [r[f"{ability}_effect"][scope]["pixel_vs_state_effect_corr"] for r in reps]
                line = "".join(
                    f"{k} {ms([s[k]['mean_diff'] for s in st])} (d {ms([s[k]['cohens_d'] for s in st])})   "
                    for k in keys
                )
                if ability == "magnet":
                    line += (
                        f"| tracked dy {ms([p['tracked_y_change']['mean_diff'] for p in px])} px, projected dy "
                        f"{ms([p['projected_y_change']['mean_diff'] for p in px])} px, corr {ms(corr)}"
                    )
                print(f"  {ability} {scope:4} {line}")
        agree = {
            c: ms([r["conditions"][c]["pixels_all"]["agree_px"]["median"] for r in reps])
            for c in ("none", "magnet", "hover")
        }
        print(f"  tracker vs own-state projection, median px: {agree}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rolesynth_root", type=Path)
    p.add_argument(
        "video_root", type=Path, nargs="+", help="the video sweep's root, and the absent one's"
    )
    p.add_argument("--gt", type=Path)
    a = p.parse_args()
    rolesynth(a.rolesynth_root, json.loads(a.gt.read_text()) if a.gt else None)
    for root in a.video_root:
        video(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
