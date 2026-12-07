"""Start windows for the DSWM arm. The DSWM is a per-camera model, so its starts are per-perspective
clips (the recording player's car is the ego, `batch.slot`) carrying the codec's precomputed
latents of that camera: N_CONTEXT latent frames (2 * N_CONTEXT video frames at 20 fps), their
states, the ego's keys at the video rate, and the map. Kept by the same task filter as the SCWM
starts (starts.keep on the latent-rate states, the last context frame being the episode's start).

Only the train split has precomputed latents, so the DSWM arm's imagined episodes start from
train-split contexts (as the SCWM's do) and its imagined evaluation uses a held-out slice of these
windows (`--n-heldout`, never trained on); RocketSim scores it on the same test-split starts as
every other arm.

    python scripts/rl_imagination/dswm_starts.py --n 4096 --out <ROOT>/dswm_starts_train.pt
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import common as C
import starts as S
import torch

from data.physical_states import canonicalize_quaternions
from dual_stream.data import create_clip_dataloader

TRAIN_LATENTS = os.environ.get(
    "RLIMAG_TRAIN_LATENTS",
    f"{os.environ.get('DATA_ROOT', 'data')}/role_multi_260605_576p_20fps_latents_train",
)
MAPS = ["CHN_Stadium_P", "cs_p", "outlaw_p"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    td = 2
    loader = create_clip_dataloader(
        index_path=S.SPLITS["train"],
        batch_size=16,
        seed=args.seed,
        clip_length=C.N_CONTEXT * td,
        clips_per_recording=2,
        exclude_physical_states=("cars.player_id", "cars.is_local"),
        omit_replays=True,
        action_keys=C.VALID_KEYS,
        target_fps=20,
        num_workers=args.workers,
        max_concurrent_threads=2,
        infinite=False,
        maps=MAPS,
        latents_dir=TRAIN_LATENTS,
    )
    keep_rows = {k: [] for k in ("latents", "states", "keys", "slot", "map_id")}
    seen = kept = 0
    start = time.time()
    for batch in loader:
        batch = batch[0] if isinstance(batch, (tuple, list)) else batch
        states = batch.physical_states.float()[:, ::td]  # latent rate, (B, N_CONTEXT, D)
        assert states.shape[1:] == (C.N_CONTEXT, C.STATE_DIM), states.shape
        states = canonicalize_quaternions(states, C.MODEL_SPEC.quaternion_index_groups())
        slot = batch.slot.long()
        ok = S.keep(states, slot, t0=C.N_CONTEXT - 1)
        seen += len(states)
        kept += int(ok.sum())
        keep_rows["latents"].append(batch.latents[ok].to(torch.bfloat16))
        keep_rows["states"].append(states[ok])
        keep_rows["keys"].append(batch.actions.key_presses[ok].to(torch.uint8))
        keep_rows["slot"].append(slot[ok])
        keep_rows["map_id"].append(batch.map_id[ok])
        if seen % 1600 < 16:
            logging.info(f"{kept}/{seen} kept ({time.time() - start:.0f}s)")
        if kept >= args.n:
            break
    out = {k: torch.cat(v)[: args.n] for k, v in keep_rows.items()}
    out |= {"names": C.NAMES, "valid_keys": C.VALID_KEYS, "seen": seen, "n_context": C.N_CONTEXT}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    logging.info(f"wrote {len(out['states'])} windows ({seen} seen) to {args.out}")


if __name__ == "__main__":
    main()
