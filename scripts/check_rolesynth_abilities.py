"""Is the RoLeSynth ground truth itself right? The App. H.3 state-only data teaches MAGNET and
HOVER only if the engine's recorded states actually show them, as the loader hands them to a
model: at the model's state rate, in its state layout, with the ego's key column.

Reads the held-out duel windows (the duels' `test.json`) on CPU, 2 s context + 2 s
generated like `probe_dual_stream_abilities.py`, and reports `_ability_physics.readouts` on
(i) the frames the ego holds the key, (ii) control windows where the key is never pressed (all
generated frames), and (iii) the ability windows' generated frames where the key is NOT held.

    python scripts/check_rolesynth_abilities.py --config <a mix arm>/checkpoint-200000 \\
        --output-json out/rolesynth_gt.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import _ability_physics as ap
import numpy as np
from omegaconf import OmegaConf

from data.physical_states import N_CARS, PhysicalStateSpec
from dual_stream.data import create_clip_dataloader
from dual_stream.model import _find_config
from training.checkpoints import resolve_checkpoint

#: The released engine-v7 prompt duels: rolesynth/ability_{magnet,hover}_duel (magnet_duel /
#: hover_duel profiles, as the App. H.3 models trained on, though those used the older v2 data).
MIXES = f"{os.environ.get('DATA_ROOT', 'data')}/rolesynth"
ABILITIES = {"magnet": "MagnetKey", "hover": "HoverKey"}
TD = 2  # the DSWM's temporal downsampling: states at 10 Hz


def collect(index: str, key: str, cfg, n_per_class: int, max_batches: int, seed: int):
    arch = cfg.model.architecture.config
    keys = list(arch.actions.valid_keys)
    col = keys.index(key)
    fps = int(arch.fps)
    n_ctx, window = 2 * fps, 4 * fps
    loader = create_clip_dataloader(
        index_path=index,
        batch_size=16,
        seed=seed,
        clip_length=window,
        clips_per_recording=8,
        exclude_physical_states=list(arch.exclude_physical_states),
        action_keys=keys,
        target_fps=fps,
        shuffle_buffer_size=16,
        max_concurrent_threads=2,
        num_workers=8,
        modality="state_only",
    )
    ability, control = [], []
    for i, batch in enumerate(loader):
        presses = batch.actions.key_presses[..., col].numpy()
        states = batch.physical_states.numpy()
        slot = batch.slot.numpy()
        for b in range(len(slot)):
            if not np.isfinite(states[b]).all():
                continue
            row = (states[b], int(slot[b]), presses[b])
            if presses[b, n_ctx:].any() and len(ability) < n_per_class:
                ability.append(row)
            elif not presses[b].any() and len(control) < n_per_class:
                control.append(row)
        if i >= max_batches or (len(ability) >= n_per_class and len(control) >= n_per_class):
            break
    return ability, control, n_ctx // TD


def latent(rows):
    states = np.stack([r[0] for r in rows])
    b, t, d = states.shape
    t = t // TD * TD
    # The model's latent rate keeps every TD-th state (DualStreamModel.latent_rate).
    states = states[:, :t:TD]
    held = ap.held_at_rate(np.stack([r[2] for r in rows]), TD)
    return states, np.array([r[1] for r in rows]), held


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="a mix arm's checkpoint (its saved config gives the layout and keys)",
    )
    parser.add_argument("--n-per-class", type=int, default=512)
    parser.add_argument("--max-batches", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(_find_config(resolve_checkpoint(args.config)))
    names = PhysicalStateSpec(
        list(cfg.model.architecture.config.exclude_physical_states)
    ).field_names
    hz = int(cfg.model.architecture.config.fps) / TD
    report = {"config": args.config, "state_hz": hz, "abilities": {}}
    for ability, key in ABILITIES.items():
        index = f"{MIXES}/ability_{ability}_duel/test.json"
        rows_a, rows_c, start = collect(
            index, key, cfg, args.n_per_class, args.max_batches, args.seed
        )
        sa, slot_a, held_a = latent(rows_a)
        sc, slot_c, _ = latent(rows_c)
        all_c = np.ones(sc.shape[:2], bool)
        entry = {
            "index": index,
            "n_ability": len(rows_a),
            "n_control": len(rows_c),
            "held": ap.readouts(sa, slot_a, held_a, start, hz, names, N_CARS),
            "ability_unheld": ap.readouts(sa, slot_a, ~held_a, start, hz, names, N_CARS),
            "control": ap.readouts(sc, slot_c, all_c, start, hz, names, N_CARS),
        }
        summary = {
            cond: {k: ap.stats(v) for k, v in entry[cond].items()}
            for cond in entry
            if isinstance(entry[cond], dict) and cond != "index"
        }
        effects = {
            k: ap.unpaired_d(entry["held"][k], entry["control"][k])
            for k in ("magnet_cos", "approach_speed", "dist_change", "ego_z", "ego_abs_vz")
        }
        report["abilities"][ability] = {
            "n_ability": len(rows_a),
            "n_control": len(rows_c),
            "summary": summary,
            "held_vs_control": effects,
        }
        print(f"== {ability} ({key}): {len(rows_a)} ability / {len(rows_c)} control windows")
        for cond, s in summary.items():
            print(f"  {cond:16} " + "  ".join(f"{k} {v['mean']:9.2f}" for k, v in s.items()))
        for k, e in effects.items():
            print(f"  held-vs-control {k:15} diff {e['mean_diff']:9.2f}  d={e['cohens_d']:.2f}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
