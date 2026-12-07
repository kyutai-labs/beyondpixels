"""Pick the kickoff clips ONCE, from a test split, and freeze them (Figure 5, middle-bottom).

The paper's prompts are SIMULATED SynthZoo kickoffs (synth_zoo/test.json); the same bank
built from the real Rocket Science test split is the control. The anchoring is source-agnostic: RoLeSynth has no countdown freeze,
so its ball sits on the centre spot exactly as the corpus's does.

    torchrun --nproc_per_node=8 scripts/build_kickoff_clip_bank.py \
        --spec-checkpoint <any arm sharing the spec> \
        --test-webdataset-index <RoSc test index.json, or a RoLeSynth test.json> \
        --clips 384 --context 80 --horizon 600 --out <bank dir>

WHY A BANK, AND NOT A LOADER SEED. Every model and every input arm must see the SAME kickoffs.
A loader hunting them inside each job does not guarantee that: its clip set depends on
`exclude_physical_states`, `--num-workers` and the world size. So the selection runs once, with
no model in the loop beyond the spec, and writes the selected windows themselves (states,
validity, actions) to disk; every rollout job reads the bank and never touches the loader. Every
arm then rolls from byte-identical prompts, so the paired bootstrap downstream is a real pairing,
`clips.json` names every (recording key, frame offset, kickoff frame) measured, and the
loader-bound hunt is paid once.

THE ANCHORING RULE. A kickoff frame is `audit_profile_bias.kickoff_mask` -- the ball within
100 uu of the centre spot and moving under 40 uu/s -- and a kickoff STARTS at a rising edge of
that mask. The recorded stream carries no phase field, so t0 is the first ball-centred still frame
in the window, a LOWER BOUND on the real countdown. It is the function the metric is computed
with, so the anchor cannot drift from the measurement.

A clip is cut so the kickoff start sits `--kickoff-prompt-frames` before the end of the prompt:
the model is shown the reset it could not have predicted, and everything the metric reads is
generated. A candidate kickoff whose window would run off either end of the drawn search window,
or that contains an invalid frame, is dropped and counted (`dropped_off_window`,
`dropped_invalid` in the bank's meta).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rich.logging import RichHandler

from data.unified_dataset import create_unified_dataloader
from physical_world_model.model import PhysicalWorldModel, _find_config
from physical_world_model.viz import FieldIndices
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ is not a package
from audit_profile_bias import kickoff_mask, kickoff_starts

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec-checkpoint",
        required=True,
        help="the arm whose exclude_physical_states / action vocabulary the bank "
        "is written in. A bank is only valid for arms sharing that spec.",
    )
    parser.add_argument("--test-webdataset-index", required=True)
    parser.add_argument("--clips", type=int, default=384)
    parser.add_argument("--context", type=int, default=80)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--kickoff-prompt-frames", type=int, default=8)
    parser.add_argument(
        "--search-window",
        type=int,
        default=2000,
        help="frames drawn per loader step to hunt kickoffs in (100 s at 20 fps)",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-scan", type=int, default=20_000)
    parser.add_argument(
        "--clip-list",
        type=Path,
        default=None,
        help="reuse an existing clips.json: keep only the (key, offset) pairs it "
        "names, so a second spec's bank holds the SAME clips as the first.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    window = args.context + args.horizon
    if args.search_window <= window:
        raise SystemExit(
            f"--search-window {args.search_window} must exceed context+horizon ({window}): the "
            "hunt needs slack on both sides of a kickoff to cut a clip out of."
        )

    settings = set_up_distributed()
    rank, world = settings.rank, settings.world_size
    device = torch.device(settings.device)
    logging.getLogger().setLevel(logging.INFO if rank == 0 else logging.WARNING)

    path = resolve_checkpoint(args.spec_checkpoint)
    model = PhysicalWorldModel.load_from_checkpoint(path, device=device).eval()
    config_path = _find_config(path)
    assert config_path is not None, f"{path}: no physical_world_model_config.yaml beside it"
    train_cfg = OmegaConf.load(config_path)
    valid_keys = list(train_cfg.dataset.actions.valid_keys)
    assert model.config.action_dim == len(valid_keys), (
        f"{path}: action_dim {model.config.action_dim} but {len(valid_keys)} valid_keys"
    )

    wanted: set[tuple[str, int]] | None = None
    if args.clip_list is not None:
        listed = json.loads(args.clip_list.read_text())["clips"]
        wanted = {(c["key"], int(c["offset"])) for c in listed}
        logger.info(f"restricting to the {len(wanted)} clips named by {args.clip_list}")

    loader = create_unified_dataloader(
        index_path=Path(args.test_webdataset_index),
        modalities=["states", "actions"],
        num_frames=args.search_window,
        target_fps=int(model.config.fps),
        valid_keys=valid_keys,
        exclude_physical_states=list(model.config.exclude_physical_states),
        n_players=model.config.n_players,
        omit_replays=bool(train_cfg.dataset.get("omit_replays", False)),
        batch_size=1,
        shuffle=True,
        seed=args.seed,
        num_workers=args.num_workers,
        infinite=True,
    )
    idx = FieldIndices(list(model.model_spec.field_names), n_players=model.config.n_players)
    per_rank = -(-args.clips // world)

    raw_bank, valid_bank, act_bank, clips = [], [], [], []
    dropped_off_window = dropped_invalid = 0
    scanned = 0
    stream = iter(loader)

    while len(raw_bank) < per_rank:
        batch, meta = next(stream)
        raw, valid, actions = model.prepare_batch(batch.to(device))
        scanned += 1
        # batch_size is in MATCHES and is 1 here, so one metadata row describes this window.
        key = str(meta[0].key)
        frame0 = int(meta[0].frame_indices[0])

        gt = raw[0].float().cpu().numpy()
        ok = valid[0].cpu().numpy()
        kicks = kickoff_starts(
            kickoff_mask(gt[:, idx.ball["location"][:2]], gt[:, idx.ball["velocity"][:2]], ok)
        )
        taken_until = -1
        for t0 in kicks:
            offset = int(t0) - args.context + args.kickoff_prompt_frames
            if offset <= taken_until:
                continue
            # A kickoff too near either edge of the drawn window cannot carry the full
            # prompt+horizon.
            if offset < 0 or offset + window > gt.shape[0]:
                dropped_off_window += 1
                continue
            if not ok[offset : offset + window].all():
                dropped_invalid += 1
                continue
            if wanted is not None and (key, offset) not in wanted:
                continue
            sl = slice(offset, offset + window)
            raw_bank.append(raw[0, sl].float().cpu().numpy())
            valid_bank.append(valid[0, sl].cpu().numpy())
            act_bank.append(actions[0, sl].float().cpu().numpy())
            clips.append(
                {
                    "key": key,
                    "offset": offset,
                    "kickoff_frame": int(t0),
                    "search_frame0": frame0,
                    "kickoff_in_clip": args.context - args.kickoff_prompt_frames,
                }
            )
            taken_until = offset + window - 1
            if len(raw_bank) >= per_rank:
                break
        if rank == 0 and scanned % 32 == 0:
            logger.info(
                f"rank0: {len(raw_bank)}/{per_rank} clips ({scanned} windows scanned, "
                f"{dropped_off_window} off-window, {dropped_invalid} invalid)"
            )
        if scanned >= args.max_scan:
            logger.warning(
                f"rank {rank}: stopping at {len(raw_bank)}/{per_rank} clips after {scanned} "
                "windows -- raise --max-scan if this split really has more kickoffs"
            )
            break
    if not raw_bank:
        raise SystemExit(f"rank {rank}: no kickoff clip found in {scanned} windows")

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"clips_rank{rank}.npz",
        raw=np.stack(raw_bank).astype(np.float32),
        valid=np.stack(valid_bank),
        actions=np.stack(act_bank).astype(np.float32),
        field_names=np.array(list(model.model_spec.field_names)),
        valid_keys=np.array(valid_keys),
        meta=json.dumps(
            {
                "spec_checkpoint": str(path),
                "index": args.test_webdataset_index,
                "context": args.context,
                "horizon": args.horizon,
                "window": window,
                "kickoff_prompt_frames": args.kickoff_prompt_frames,
                "search_window": args.search_window,
                "seed": args.seed,
                "exclude_physical_states": list(model.config.exclude_physical_states),
                "action_dim": model.config.action_dim,
                "windows_scanned": scanned,
                "dropped_off_window": dropped_off_window,
                "dropped_invalid": dropped_invalid,
                "clips": clips,
            }
        ),
    )
    logger.warning(
        f"rank {rank}: wrote {len(raw_bank)} clips "
        f"({dropped_off_window} off-window, {dropped_invalid} invalid)"
    )
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
