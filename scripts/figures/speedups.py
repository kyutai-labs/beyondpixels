"""Tabulate the efficiency sweep's speedups arm (sweeps/paper/efficiency.py, arm `speedups`):
batch-1 ms per latent frame and best per-player ms of every (stack, model, decode) under each
compile mode, and the ratios that price each change:

    frozen_context   eager_legacy / eager    the FrozenContext denoise path (bit-identical)
    graphs           eager / graphs          the CUDA-graphed denoise step (opt-in)
    graphs_vs_compile compile / graphs       against the paper's compiled column
    decoder_kv_cache window / kv_cache       the renderer's decoder kv-cache (scwm, NOT
                                             output-identical: priced, not adopted)

    python scripts/figures/speedups.py --bench-dir <efficiency run dir> --output speedups.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

RATIOS = {
    "frozen_context": ("eager_legacy", "eager"),
    "graphs": ("eager", "graphs"),
    "graphs_vs_compile": ("compile", "graphs"),
}


def mode_of(item: dict) -> str:
    return item.get("mode", "compile" if item["compile"] else "eager")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    table: dict = defaultdict(dict)
    for path in sorted(args.bench_dir.rglob("bench_*.json")):
        if path.name.endswith(".error.json"):
            continue
        item = json.loads(path.read_text())
        if not item.get("rows") or item.get("sampler_steps"):
            continue
        key = f"{item['stack']}_{item.get('pwm') or item.get('vwm')}"
        decode = item.get("decode", "window")
        table[key][f"{mode_of(item)}/{decode}"] = {
            "ms_batch1": item["rows"][0]["ms_per_latent_frame"],
            "components_ms_batch1": item["rows"][0]["components_ms"],
            "ms_per_player_best": min(r["ms_per_latent_frame_per_player"] for r in item["rows"]),
        }

    out = {}
    for key, modes in sorted(table.items()):
        ratios = {}
        for name, (slow, fast) in RATIOS.items():
            for decode in ("window", "kv_cache"):
                a, b = modes.get(f"{slow}/{decode}"), modes.get(f"{fast}/{decode}")
                if a and b:
                    ratios[f"{name}/{decode}"] = a["ms_batch1"] / b["ms_batch1"]
        for mode in ("eager_legacy", "eager", "compile", "graphs"):
            a, b = modes.get(f"{mode}/window"), modes.get(f"{mode}/kv_cache")
            if a and b:
                ratios[f"decoder_kv_cache/{mode}"] = (
                    a["components_ms_batch1"]["decode"] / b["components_ms_batch1"]["decode"]
                )
        out[key] = {"modes": modes, "speedup_batch1": ratios}
        for name, value in sorted(ratios.items()):
            print(f"{key:80s} {name:32s} {value:6.2f}x")
    args.output.write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
