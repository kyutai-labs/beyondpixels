"""Extract the task's start windows from the corpus: N_CONTEXT + HORIZON frames at 10 fps of real
play (states in the transition model's layout, quaternions canonicalized, every car slot's routed
keys), kept when they fit the task (common.py docstring). The train split feeds policy training
(imagined episodes start from its contexts); the test split is the held-out evaluation set for
both the world models and RocketSim.

    cd <repo> && pixi run --frozen uv run --no-sync --frozen python scripts/rl_imagination/starts.py \
        --split train --n 20000 --out <ROOT>/starts_train.pt
    ... --split test --n 2048 --clips-per-recording 256 --passes 8 --out <ROOT>/starts_test.pt
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import common as C
import torch

from data.unified_dataset import create_unified_dataloader
from physical_world_model.model import PhysicalWorldModel, PhysicalWorldModelConfig

_DATA = os.environ.get("DATA_ROOT", "data")
SPLITS = {
    "train": os.environ.get(
        "RLIMAG_TRAIN_INDEX",
        f"{_DATA}/role_multi_260605_576p_20fps_physics_train_label_v4/index.json",
    ),
    "test": os.environ.get(
        "RLIMAG_TEST_INDEX",
        f"{_DATA}/role_multi_260605_576p_20fps_physics_test_label_v4/index.json",
    ),
}
T = C.N_CONTEXT + C.HORIZON
T0 = C.N_CONTEXT - 1  # the episode's first state (last context frame)


def keep(raw: torch.Tensor, ego: torch.Tensor, t0: int = T0) -> torch.Tensor:
    """(B, T, D) model-layout windows -> (B,) bool: the windows that fit the task, frame `t0`
    being the episode's start."""
    b = len(raw)
    ok = ~raw.isnan().any(dim=(1, 2))
    raw = torch.nan_to_num(raw)
    cars = raw[..., C.CAR0 : C.CAR0 + 4 * C.CAR_DIM].unflatten(-1, (4, C.CAR_DIM))
    car_pos = cars[..., C.OFF["location.x"] : C.OFF["location.x"] + 3]  # (B, T, 4, 3)
    ball = raw[..., C.BALL_POS]
    objs = torch.cat([ball[:, :, None], car_pos], dim=2)
    in_box = (objs[..., 1].abs() < 4900) & (objs[..., 0].abs() + objs[..., 1].abs() < 7700)
    ok &= in_box[:, t0].all(dim=-1)  # the flat arena only has to hold the start
    ok &= (cars[..., C.OFF["is_demolished"]] < 0.5).all(dim=(1, 2))
    score = raw[..., [C.col("game.score_blue"), C.col("game.score_orange")]]
    ok &= (score == score[:, :1]).all(dim=(1, 2))
    s0 = raw[:, t0]
    e0 = C.ego_block(s0, ego)
    speed = cars[:, t0, :, C.OFF["velocity.x"] : C.OFF["velocity.x"] + 3].norm(dim=-1)
    ok &= speed.max(dim=-1).values > 50  # not the kickoff countdown
    ok &= e0[:, C.OFF["is_on_ground"]] > 0.5
    d0 = C.ball_distance(s0, ego)
    ok &= (d0 > 500) & (d0 < 3000)
    ok &= s0[:, C.BALL_POS[2]] < 300
    ok &= s0[:, C.BALL_POS[1]].abs() < 4000
    assert ok.shape == (b,)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passes", type=int, default=1, help="passes over the split, seeds seed..")
    ap.add_argument("--horizon", type=int, default=C.HORIZON, help="future frames kept per window")
    ap.add_argument(
        "--clips-per-recording", type=int, default=16,
        help="windows drawn per recording; the test split has only 60 matches, so draw more there",
    )  # fmt: skip
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # prepare_batch only reads the config's layout: a tiny untrained model routes the actions
    router = PhysicalWorldModel(
        PhysicalWorldModelConfig(hidden_dim=64, n_layers=1, fps=C.FPS, clip_length=40)
    )
    assert router.model_spec.field_names == C.NAMES
    states, actions, egos = [], [], []
    seen, kept, start = 0, 0, time.time()
    starts_seen: set[bytes] = set()
    for p in range(args.passes):
        # each pass draws windows at other offsets; the test split is small enough to exhaust
        loader = create_unified_dataloader(
            index_path=SPLITS[args.split],
            modalities=["states", "actions"],
            valid_keys=C.VALID_KEYS,
            batch_size=32,
            num_frames=C.N_CONTEXT + args.horizon,
            target_fps=C.FPS,
            action_target_fps=C.FPS,
            n_players=4,
            clips_per_recording=args.clips_per_recording,
            exclude_physical_states=["cars.is_local"],
            omit_replays=True,
            shuffle=True,
            seed=args.seed + p,
            infinite=False,
            num_workers=args.workers,
            max_concurrent_threads=1,
            prefetch_factor=2,
        )
        for batch, _ in loader:
            raw, _valid, act = router.prepare_batch(batch)
            ego = (router.slot_ranks(batch.physical_states.float()) == 0).long().argmax(-1)
            ok = keep(raw, ego)
            for i in ok.nonzero().flatten().tolist():  # the same start drawn twice counts once
                key = raw[i, T0].numpy().tobytes()
                if key in starts_seen:
                    ok[i] = False
                starts_seen.add(key)
            seen += len(raw)
            kept += int(ok.sum())
            states.append(raw[ok])
            actions.append(act[ok].to(torch.uint8))
            egos.append(ego[ok])
            if len(states) % 50 == 0:
                logging.info(f"pass {p}: {kept}/{seen} kept ({time.time() - start:.0f}s)")
            if kept >= args.n:
                break
        if kept >= args.n:
            break
    out = {
        "states": torch.cat(states)[: args.n].float(),
        "actions": torch.cat(actions)[: args.n],
        "ego_slot": torch.cat(egos)[: args.n],
        "names": C.NAMES,
        "valid_keys": C.VALID_KEYS,
        "split": args.split,
        "n_context": C.N_CONTEXT,
        "horizon": args.horizon,
        "seen": seen,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    logging.info(f"wrote {len(out['states'])} windows ({seen} seen) to {args.out}")


if __name__ == "__main__":
    main()
