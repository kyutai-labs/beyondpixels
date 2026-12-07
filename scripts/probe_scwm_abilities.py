"""Appendix H.1 (SCWM side): does the transition model treat MagnetKey and HoverKey as CAUSES -
actions whose deletion changes the future - or memorise the resulting motion as ambient dynamics?

The statistics and JSON are the DSWM probe's (`scripts/probe_dual_stream_abilities.py`,
imported, not copied), so the two tables are read alike.

The counterfactual is the whole probe: delete the ability key from the **generated span only**,
context untouched, and measure how much worse the rollout's position error gets (ball for
MagnetKey, which pulls the ball; mean car for HoverKey). Ability windows have a player press the
key somewhere in the generated span; control windows never press it anywhere. Three readings:

  * learned as an action - ability windows about as accurate as control, and deleting the key
    hurts (d > 0);
  * memorised as ambient dynamics - accurate, but indifferent to the key;
  * never learned - ability windows simply worse, key or no key. The control arm, trained on
    the same zoo2 data without a single ability clip, must read this way.

`--control-key` (default Tab, which RoLeSynth never presses) is deleted the same way, the DSWM
probe's brittleness control.

The protocol, against the two it mirrors:

    old SCWM probe              DSWM probe                  this probe
    20 fps, 40 + 40 frames      2 s + 2 s at its 10 Hz      2 s + 2 s at the model's fps
    any player holds the key    the clip's ego holds it     any player (`--classify-on`)
    all four cars conditioned   the ego's keys (per clip)   all four (`--conditioned`)
    512 + 512 windows           512 + 512                   512 + 512
    d, no interval              d + clip bootstrap          d + clip bootstrap (same code)

Why "any player" and all four cars: a rollout here is one MATCH, and its default conditioning is
the lowest-player_id car alone. In every RoLeSynth ability duel the two ability players are team
1 (player_id 1002 and 1003) and the ego is a team-0 zoo2 car, so an ego-only probe would find no
ability window at all. The DSWM's clips are per perspective, so its "ego" can be an ability
player; conditioning every car that pressed is the SCWM's equivalent, and conditioning all four is
in distribution for a model trained on all four streams (the Figure 5 recipe, 10% dropout).
`--classify-on ego --conditioned ego` gives the serving setting for an ego-only model.

Each condition's rollouts are seeded alike, so a key-deletion pair shares every noise draw and
differs by the key alone. Writes one JSON with every per-window error and the effects.

    torchrun --nproc_per_node=8 scripts/probe_scwm_abilities.py \\
        --index <ability mixes>/prompt_zoo2_magnet_duel/test_index.json --key MagnetKey \\
        --checkpoints abilities_k20=<run>/checkpoint-20000 control_k20=<run>/checkpoint-20000 \\
        --output-json <dir>/magnet.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ is not a package

from probe_dual_stream_abilities import gathered, paired_effect, seeded, summary

from data.unified_dataset import create_unified_dataloader, dataset_kwargs
from physical_world_model.model import PhysicalWorldModel, _find_config
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(format="%(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

CONTEXT_SECONDS = 2.0
GENERATE_SECONDS = 2.0
READOUT = {"MagnetKey": "ball", "HoverKey": "car"}


def collect_windows(
    model: PhysicalWorldModel,
    batches,
    key_col: int,
    n_context: int,
    n_per_class: int,
    max_batches: int,
    classify_on: str,
    device: torch.device,
):
    """(ability, control) lists of (raw, valid, actions, ego) rows, classified on the GENERATED
    span: an ability window has the key held there (by any player, or by the ego car), a control
    window holds it nowhere, by no one - a press in the context would still announce a pull."""
    ability: list[tuple[torch.Tensor, ...]] = []
    control: list[tuple[torch.Tensor, ...]] = []
    for i, (batch, _) in enumerate(batches):
        if i >= max_batches or (len(ability) >= n_per_class and len(control) >= n_per_class):
            break
        raw, valid, actions = model.prepare_batch(batch.to(device))
        ego = model._ego_conditioned
        assert ego is not None
        held = actions[..., key_col] > 0  # (G, T, P)
        if classify_on == "ego":
            held = held & ego[:, None, :]
        in_generated = held[:, n_context:].flatten(1).any(1)
        anywhere = (actions[..., key_col] > 0).flatten(1).any(1)
        clean = valid.all(dim=1)  # a NaN frame anywhere makes the span error incomparable
        for g in range(raw.shape[0]):
            if not clean[g]:
                continue
            row = (raw[g].cpu(), valid[g].cpu(), actions[g].cpu(), ego[g].cpu())
            if in_generated[g] and len(ability) < n_per_class:
                ability.append(row)
            elif not anywhere[g] and len(control) < n_per_class:
                control.append(row)
    return ability, control


def stack(rows) -> tuple[torch.Tensor, ...]:
    return tuple(torch.stack(column) for column in zip(*rows))


def zero_key(actions: torch.Tensor, key_col: int, n_context: int) -> torch.Tensor:
    """The counterfactual: the key deleted from the generated span only, for every player."""
    out = actions.clone()
    out[:, n_context:, :, key_col] = 0
    return out


def position_errors(model: PhysicalWorldModel, pred: torch.Tensor, truth: torch.Tensor):
    """Per-window mean ball / mean car position L2 over the frames passed in, in uu."""
    groups = torch.tensor(model.position_groups, device=pred.device)  # (1 + P, 3)
    pred, truth = pred.float(), torch.nan_to_num(truth).float()
    err = (pred[..., groups] - truth[..., groups]).norm(dim=-1)  # (N, T, 1 + P)
    return err[..., 0].mean(1).tolist(), err[..., 1:].mean(-1).mean(1).tolist()


def rollout_errors(
    model: PhysicalWorldModel,
    raw: torch.Tensor,
    valid: torch.Tensor,
    actions: torch.Tensor,
    conditioned: torch.Tensor,
    n_context: int,
    chunk: int,
    seed: int,
    device: torch.device,
):
    """Per-window (ball, car) error over the generated span; one seed per call, so two calls
    that differ only in `actions` share every noise draw."""
    ball: list[float] = []
    car: list[float] = []
    with seeded(seed):
        for i in range(0, raw.shape[0], chunk):
            r, v = raw[i : i + chunk].to(device), valid[i : i + chunk].to(device)
            a, c = actions[i : i + chunk].to(device), conditioned[i : i + chunk].to(device)
            with (
                torch.no_grad(),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                pred = model.rollout_states(r, v, a, n_context, conditioned=c)
            b, k = position_errors(model, pred[:, n_context:], r[:, n_context:])
            ball += b
            car += k
    return ball, car


def run_conditions(
    model: PhysicalWorldModel,
    ability: tuple[torch.Tensor, ...],
    control: tuple[torch.Tensor, ...],
    key_col: int,
    control_col: int,
    n_context: int,
    conditioned: str,
    chunk: int,
    seed: int,
    device: torch.device,
) -> dict[str, tuple[list[float], list[float]]]:
    """The four conditions of one model: ability, ability with the key deleted, ability with
    the control key deleted, control."""

    def mask(rows: tuple[torch.Tensor, ...]) -> torch.Tensor:
        ego = rows[3]
        return torch.ones_like(ego) if conditioned == "all" else ego

    actions = ability[2]
    variants = {
        "ability": (ability, actions),
        "ability_key_zeroed": (ability, zero_key(actions, key_col, n_context)),
        "ability_control_key_zeroed": (ability, zero_key(actions, control_col, n_context)),
        "control": (control, control[2]),
    }
    return {
        name: rollout_errors(
            model, rows[0], rows[1], acts, mask(rows), n_context, chunk, seed, device
        )
        for name, (rows, acts) in variants.items()
    }


def effects(entry: dict, bootstrap: int, seed: int) -> dict:
    """Summaries, the two paired deletion effects and the ability/control ratio, per read-out."""
    for name in ("ability", "ability_key_zeroed", "ability_control_key_zeroed", "control"):
        entry[name]["summary"] = {k: summary(entry[name][k]) for k in ("ball", "car")}
    for effect, condition in (
        ("key_zeroed_effect", "ability_key_zeroed"),
        ("control_key_zeroed_effect", "ability_control_key_zeroed"),
    ):
        entry[effect] = {
            k: paired_effect(entry[condition][k], entry["ability"][k], bootstrap, seed)
            for k in ("ball", "car")
        }
    entry["ability_control_ratio"] = {
        k: entry["ability"]["summary"][k]["mean"] / entry["control"]["summary"][k]["mean"]
        for k in ("ball", "car")
    }
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="label=path ...")
    parser.add_argument("--index", required=True, help="an ability prompt mix's test_index.json")
    parser.add_argument("--key", required=True, choices=sorted(READOUT))
    parser.add_argument("--control-key", default="Tab")
    parser.add_argument("--classify-on", choices=("any", "ego"), default="any")
    parser.add_argument("--conditioned", choices=("all", "ego"), default="all")
    parser.add_argument("--n-per-class", type=int, default=512, help="global, across ranks")
    parser.add_argument("--max-batches", type=int, default=2000, help="per rank, scan cap")
    parser.add_argument("--batch-size", type=int, default=16, help="matches per scanned batch")
    parser.add_argument("--chunk", type=int, default=32, help="rollout batch")
    parser.add_argument("--clips-per-recording", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    # A launcher may hand the label=path list over as one quoted string.
    args.checkpoints = [c for item in args.checkpoints for c in item.split()]

    settings = set_up_distributed()
    device = torch.device("cuda", settings.device)
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)
    labeled = [(label, resolve_checkpoint(path)) for label, path in
               (c.split("=", 1) for c in args.checkpoints)]  # fmt: skip

    # The first checkpoint's saved config supplies the data plumbing; every checkpoint must
    # share it, or the collected windows would not mean the same thing to each model.
    configs = [OmegaConf.load(_find_config(path)) for _, path in labeled]
    valid_keys = list(configs[0].dataset.actions.valid_keys)
    for cfg in configs[1:]:
        assert list(cfg.dataset.actions.valid_keys) == valid_keys, "arms disagree on the keys"
    assert args.key in valid_keys, f"{args.key} is not in this {len(valid_keys)}-key vocabulary"
    key_col, control_col = valid_keys.index(args.key), valid_keys.index(args.control_key)

    first = PhysicalWorldModel.load_from_checkpoint(labeled[0][1], device=device).eval()
    fps = int(first.config.fps)
    n_context = round(CONTEXT_SECONDS * fps)
    window = n_context + round(GENERATE_SECONDS * fps)

    loader = create_unified_dataloader(
        index_path=Path(args.index),
        modalities=["states", "actions"],
        valid_keys=valid_keys,
        batch_size=args.batch_size,
        num_frames=window,
        target_fps=fps,
        action_target_fps=fps,
        n_players=first.config.n_players,
        clips_per_recording=args.clips_per_recording,
        exclude_physical_states=list(first.config.exclude_physical_states),
        omit_replays=False,
        shuffle=True,
        seed=args.seed,  # the loader offsets it by rank and worker
        infinite=False,
        num_workers=args.num_workers,
        max_concurrent_threads=1,
        prefetch_factor=2,
        **dataset_kwargs(configs[0].dataset),  # the state schema (ability fields), if any
    )
    per_rank = -(-args.n_per_class // settings.world_size)
    ability_rows, control_rows = collect_windows(
        first, loader, key_col, n_context, per_rank, args.max_batches, args.classify_on, device
    )
    short = torch.tensor([min(len(ability_rows), len(control_rows)) == 0], device=device)
    if dist.is_initialized():
        dist.all_reduce(short)  # every rank raises together, or the others hang on a collective
    assert not bool(short.item()), (
        f"a rank collected no windows for {args.key}: raise --max-batches or lower --n-per-class"
    )
    logger.info(
        f"rank {settings.rank}: {len(ability_rows)} ability / {len(control_rows)} control windows"
    )
    ability, control = stack(ability_rows), stack(control_rows)
    del first

    results: dict[str, dict] = {}
    for label, path in labeled:
        model = PhysicalWorldModel.load_from_checkpoint(path, device=device).eval()
        assert int(model.config.fps) == fps, "arms disagree on the frame rate"
        conditions = run_conditions(
            model, ability, control, key_col, control_col, n_context,
            args.conditioned, args.chunk, args.seed, device,
        )  # fmt: skip
        entry = {name: {"ball": gathered(b), "car": gathered(c)} for name, (b, c) in conditions.items()}  # fmt: skip
        if settings.is_main_process:
            results[label] = effects(entry, args.bootstrap, args.seed)
            readout = READOUT[args.key]
            z = entry["key_zeroed_effect"][readout]
            sham = entry["control_key_zeroed_effect"][readout]
            logger.info(
                f"{label:16} {readout} err: ability {entry['ability']['summary'][readout]['mean']:8.1f}"
                f"  control {entry['control']['summary'][readout]['mean']:8.1f}"
                f"  key-zeroed {z['mean_diff']:+.2f} (d={z['cohens_d']:.3f})"
                f"  [{args.control_key}-zeroed d={sham['cohens_d']:.3f}]"
            )
        del model
        torch.cuda.empty_cache()

    if settings.is_main_process:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "key": args.key,
            "control_key": args.control_key,
            "readout": READOUT[args.key],
            "index": args.index,
            "fps": fps,
            "state_hz": fps,
            "n_context_states": n_context,
            "n_generate_states": window - n_context,
            "mode": "states (transition model)",
            "classified_on": args.classify_on,
            "conditioned": args.conditioned,
            "bootstrap": args.bootstrap,
            "checkpoints": {label: str(path) for label, path in labeled},
            "models": results,
        }
        args.output_json.write_text(json.dumps(payload, indent=2, default=float) + "\n")
        logger.info(f"Wrote {args.output_json}")
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
