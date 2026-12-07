"""Appendix H.1, SCWM side: the ability-probe table, from the probe's JSON(s).

    python scripts/figures/appf1_scwm_table.py <magnet probe.json> <hover probe.json> \\
        [--out <dir>]

One block per key, one row per model, the layout of paper_facts section 12.2: the read-out's
error on ability and control windows, their ratio, the extra error when the key is deleted from
the generated span (and as a share of the ability error), Cohen's d with its clip-bootstrap
interval, and the same d for deleting Tab (never pressed: a learned ability moves on the key and
not on Tab). The old 20 fps numbers (v3 zoo arms) are printed under each block for reference;
absolute uu are not comparable across the two (different windows, different data generations),
the ratio, the sign and d are.

Writes <out>/appf1_scwm_table.md and <out>/appf1_scwm_table.json (the rows, machine-readable).
Works on the DSWM probe's JSON too (scripts/probe_dual_stream_abilities.py): same schema.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

READOUT = {"MagnetKey": "ball", "HoverKey": "car"}

#: The submitted numbers, from the old 20 fps 704w arms:
#: (ability, control, key-zeroed +uu, d).
OLD = {
    "MagnetKey": {
        "zoo_abilities_704w": (288.3, 218.3, 103.6, 0.42),
        "zoo_abilities_704w_k20": (165.2, 116.4, 177.8, 0.70),
        "zoo_only_704w": (426.7, 233.5, -0.5, -0.08),
    },
    "HoverKey": {
        "zoo_abilities_704w": (254.9, 300.2, 26.8, 0.52),
        "zoo_abilities_704w_k20": (118.3, 152.7, 98.7, 0.94),
        "zoo_only_704w": (300.0, 313.0, -0.3, -0.06),
    },
}


def rows(payload: dict) -> list[dict]:
    key = payload["key"]
    readout = payload.get("readout", READOUT[key])
    out = []
    for label, entry in payload["models"].items():
        ability = entry["ability"]["summary"][readout]["mean"]
        control = entry["control"]["summary"][readout]["mean"]
        zeroed = entry["key_zeroed_effect"][readout]
        sham = entry["control_key_zeroed_effect"][readout]
        out.append(
            {
                "key": key,
                "readout": readout,
                "model": label,
                "n_ability": entry["ability"]["summary"][readout]["n"],
                "n_control": entry["control"]["summary"][readout]["n"],
                "ability_uu": ability,
                "control_uu": control,
                "ratio": ability / control,
                "key_zeroed_uu": zeroed["mean_diff"],
                "key_zeroed_share": zeroed["mean_diff"] / ability,
                "d": zeroed["cohens_d"],
                "d_ci": zeroed.get("cohens_d_ci"),
                "resolved": zeroed.get("resolved"),
                "control_key_d": sham["cohens_d"],
            }
        )
    return out


def _ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""


def markdown(table: list[dict], control_key: str) -> str:
    lines = []
    for key in dict.fromkeys(r["key"] for r in table):
        block = [r for r in table if r["key"] == key]
        lines += [
            f"**{key}, {block[0]['readout']} position error (uu)**",
            "",
            (
                "| model | ability | control | ratio | key-zeroed + | (% of ability err) "
                f"| d [95% CI] | {control_key}-zeroed d |"
            ),
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in block:
            lines.append(
                f"| {r['model']} | {r['ability_uu']:.1f} | {r['control_uu']:.1f} | {r['ratio']:.2f}"
                f" | {r['key_zeroed_uu']:+.1f} | {100 * r['key_zeroed_share']:.0f}%"
                f" | {r['d']:.2f} {_ci(r['d_ci'])} | {r['control_key_d']:.2f} |"
            )
        for model, (ab, ct, zeroed, d) in OLD.get(key, {}).items():
            lines.append(
                f"| *old: {model}* | *{ab:.1f}* | *{ct:.1f}* | *{ab / ct:.2f}* | *{zeroed:+.1f}*"
                f" | *{100 * zeroed / ab:.0f}%* | *{d:.2f}* | |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probes", nargs="+", type=Path, help="probe JSONs, one per key")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    payloads = [json.loads(p.read_text()) for p in args.probes]
    table = [row for payload in payloads for row in rows(payload)]
    text = markdown(table, payloads[0].get("control_key", "Tab"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "appf1_scwm_table.md").write_text(text + "\n")
    (args.out / "appf1_scwm_table.json").write_text(
        json.dumps({"probes": [str(p) for p in args.probes], "rows": table}, indent=2) + "\n"
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
