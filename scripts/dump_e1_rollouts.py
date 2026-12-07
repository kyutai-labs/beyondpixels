"""Figure 5, middle-bottom: roll one frozen kickoff bank under three inputs for car 0, and bank
the generated states (scored by e1_input_matters.py).

    torchrun --nproc_per_node=8 scripts/dump_e1_rollouts.py \
        --checkpoint <arm>/checkpoint-100000 --bank <clip bank dir> \
        --arm none --out <dir>

THE MEASUREMENT. One car (slot 0) has its keys overridden for `--override-seconds` after the
kickoff release while the other three seats keep their recorded keys. Three arms, same clips:

    recorded   car 0 keeps its own recorded keys (the baseline)
    none       car 0 presses nothing at all
    reverse    car 0 holds the brake/reverse key (S); the sanity check, expect ~0% commitment

WHAT THIS SCRIPT IS NOT. It never selects clips. `build_kickoff_clip_bank.py` did that once and
froze the result; this reads the bank and never touches a loader, so every arm and every model
roll from byte-identical prompts and the paired bootstrap downstream is a real pairing.

THREE TRAPS, HANDLED EXPLICITLY.

1. THE CONDITIONING MASK. `prepare_batch` records `_ego_conditioned = slot_ranks == 0`,
   so by default the model conditions on the EGO car's action stream only and `_conditioning`
   multiplies every other car's encoded actions by zero. This probe changes ONE car in four. Under
   the default, three probes in four would ask the model to answer a key it cannot see and the
   response would be identically zero -- not a collapsed effect, a MASKED one, and a probe that
   changes one car in four would measure a quarter of the true effect. These arms trained with
   `action_dropout: 0.1`, i.e. ~90% of all four cars' slots kept, so conditioning on all four IS
   the training distribution. `--conditioning all` is therefore the default here, and `ego` is
   kept only as the control that demonstrates the mask is what it is said to be. The bank is read
   without `prepare_batch`, so the mask is built here and passed EXPLICITLY -- the implicit
   default would be `None` and would assert.

2. "NO KEY PRESSED" IS A PRESSED-NOTHING, NOT AN UNKNOWN. On this lineage an all-zero action row
   under `conditioned=True` means "this driver held nothing", while `conditioned=False` means
   "this driver's input is not observed" -- which is what action dropout trains. They are
   different questions and only the first is asked here. `none` writes an all-zero row and leaves
   the car CONDITIONED.

3. THE SAMPLER (flow head, 10 steps -- every rollout is a SAMPLE, not a function). The seed is
   pinned per batch from `--sampler-seed` and the batch composition is fixed by the bank's order,
   so the three arms draw the same noise and the pairing holds. Seeding per CLIP is not possible
   inside a batched rollout, and is not needed: identical batching plus one seed per batch gives
   the same property. `--samples` re-rolls the whole bank with a different offset for a cheap
   second draw.

THE HORIZON DOES NOT AFFECT THE MEASUREMENT. The committed test reads generated frames 0..40
(`audit_profile_bias.COMMIT_F`, 2 s), and generation is autoregressive, so frame t is independent
of how many frames follow it: a shorter `--horizon` gives bit-identical numbers under a fixed
seed, for 11 trunk forwards per frame less.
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

from physical_world_model.model import PhysicalWorldModel, _find_config
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ is not a package

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger(__name__)


def load_bank(bank: Path, rank: int, world: int):
    """The frozen clip bank -> this rank's share, as one contiguous slice of a stable order.

    The bank's files are read in sorted order and concatenated, then sliced by rank. Sorting is
    what makes the order a property of the BANK rather than of the filesystem, so two jobs at
    different world sizes still cover the same clips in the same sequence.
    """
    files = sorted(bank.glob("clips_rank*.npz"))
    if not files:
        raise SystemExit(f"no clips_rank*.npz under {bank}")
    raws, valids, acts, clips = [], [], [], []
    meta = None
    for f in files:
        d = np.load(f, allow_pickle=False)
        m = json.loads(str(d["meta"]))
        if meta is None:
            meta = m
            field_names = [str(n) for n in d["field_names"]]
            valid_keys = [str(k) for k in d["valid_keys"]]
        else:
            for k in ("context", "horizon", "exclude_physical_states", "action_dim", "index"):
                assert m[k] == meta[k], f"{f}: bank shard disagrees on {k}"
        raws.append(d["raw"])
        valids.append(d["valid"])
        acts.append(d["actions"])
        clips.extend(m["clips"])
    raw = np.concatenate(raws)
    valid = np.concatenate(valids)
    actions = np.concatenate(acts)
    n = raw.shape[0]
    lo = (n * rank) // world
    hi = (n * (rank + 1)) // world
    return (
        raw[lo:hi],
        valid[lo:hi],
        actions[lo:hi],
        clips[lo:hi],
        field_names,
        valid_keys,
        meta,
        (lo, hi, n),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--arm", choices=("recorded", "none", "reverse"), required=True)
    parser.add_argument("--override-seat", type=int, default=0, choices=(0, 1, 2, 3))
    parser.add_argument("--override-seconds", type=float, default=3.0)
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="generated frames; defaults to the bank's full horizon",
    )
    parser.add_argument("--conditioning", choices=("all", "ego"), default="all")
    parser.add_argument("--sampler-seed", type=int, default=1729)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    settings = set_up_distributed()
    rank, world = settings.rank, settings.world_size
    device = torch.device(settings.device)
    logging.getLogger().setLevel(logging.INFO if rank == 0 else logging.WARNING)

    path = resolve_checkpoint(args.checkpoint)
    model = PhysicalWorldModel.load_from_checkpoint(path, device=device).eval()
    config_path = _find_config(path)
    assert config_path is not None
    train_cfg = OmegaConf.load(config_path)

    raw_np, valid_np, act_np, clips, field_names, valid_keys, meta, (lo, hi, n) = load_bank(
        args.bank, rank, world
    )

    # THE BANK MUST BE THIS MODEL'S OWN SPEC. A 121-dim model pointed at a 125-column bank does
    # not fail, it silently shifts every column. Checked, not assumed.
    assert list(model.config.exclude_physical_states) == list(meta["exclude_physical_states"]), (
        f"bank was written with exclude_physical_states={meta['exclude_physical_states']} but "
        f"{path} has {list(model.config.exclude_physical_states)}: different column layouts"
    )
    assert model.config.action_dim == meta["action_dim"] == len(valid_keys)
    assert list(train_cfg.dataset.actions.valid_keys) == valid_keys, (
        "bank's action vocabulary is not this checkpoint's"
    )
    assert list(model.model_spec.field_names) == field_names

    context = meta["context"]
    horizon = args.horizon if args.horizon is not None else meta["horizon"]
    if horizon > meta["horizon"]:
        raise SystemExit(f"--horizon {horizon} exceeds the bank's {meta['horizon']}")
    window = context + horizon
    override_frames = round(args.override_seconds * model.config.fps)
    # W/A/S/D are the one part of the vocabulary both conventions agree on; the mouse/keyboard
    # alias split is about boost and jump, not the brake.
    reverse_key = valid_keys.index("S")
    assert reverse_key == 2, f"S is at index {reverse_key}, not the expected 2: check the vocab"

    logger.info(
        f"rank {rank}: clips [{lo}:{hi}) of {n}; arm={args.arm} horizon={horizon} "
        f"override={override_frames}f seat={args.override_seat} cond={args.conditioning}"
    )

    n_mine = raw_np.shape[0]
    gen_bank, gt_bank, prompt_bank, sample_bank = [], [], [], []
    for s in range(args.samples):
        for b0 in range(0, n_mine, args.batch):
            b1 = min(b0 + args.batch, n_mine)
            r = torch.from_numpy(raw_np[b0:b1, :window]).to(device)
            v = torch.from_numpy(valid_np[b0:b1, :window]).to(device)
            a = torch.from_numpy(act_np[b0:b1, :window]).to(device).clone()
            if args.arm != "recorded":
                end = context + override_frames
                a[:, context:end, args.override_seat, :] = 0.0
                if args.arm == "reverse":
                    a[:, context:end, args.override_seat, reverse_key] = 1.0
            cond = torch.ones(r.shape[0], model.config.n_players, dtype=torch.bool, device=device)
            if args.conditioning == "ego":
                cond[:, 1:] = False
            # Identical across the three arms by construction: same bank, same order, same batch
            # boundaries, same seed. That is what makes the downstream pairing a pairing.
            torch.manual_seed(args.sampler_seed + 1_000_003 * s + 101 * (lo + b0))
            with (
                torch.no_grad(),
                torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"),
            ):
                pred = model.rollout_states(r, v, a, context, conditioned=cond)
            gen_bank.append(pred[:, context:].float().cpu().numpy())
            gt_bank.append(r[:, context:].float().cpu().numpy())
            prompt_bank.append(r[:, :context].float().cpu().numpy())
            sample_bank.append(np.full(b1 - b0, s, np.int32))
            if rank == 0:
                logger.info(f"rank0: sample {s}, clips {b0}-{b1} of {n_mine}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"rollouts_rank{rank}.npz"
    np.savez_compressed(
        out,
        gen=np.concatenate(gen_bank).astype(np.float32),
        gt=np.concatenate(gt_bank).astype(np.float32),
        prompt_tail=np.concatenate(prompt_bank).astype(np.float32),
        sample=np.concatenate(sample_bank),
        kickoff_in_clip=np.array([c["kickoff_in_clip"] for c in clips] * args.samples, np.int32),
        field_names=np.array(field_names),
        meta=json.dumps(
            {
                "checkpoint": str(path),
                "bank": str(args.bank),
                "arm": args.arm,
                "context": context,
                "horizon": horizon,
                "fps": model.config.fps,
                "override_seat": args.override_seat,
                "override_frames": override_frames,
                "conditioning": args.conditioning,
                "sampler_seed": args.sampler_seed,
                "samples": args.samples,
                "clip_slice": [lo, hi, n],
                "clips": clips,
                "bank_meta": {
                    k: meta[k]
                    for k in (
                        "index",
                        "spec_checkpoint",
                        "seed",
                        "kickoff_prompt_frames",
                        "dropped_off_window",
                        "dropped_invalid",
                    )
                },
            }
        ),
    )
    logger.warning(f"rank {rank}: wrote {out} ({np.concatenate(gen_bank).shape[0]} rollouts)")
    # No barrier: each rank owns its own output file and nothing collective is pending.
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
