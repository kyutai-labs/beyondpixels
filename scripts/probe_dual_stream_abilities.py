"""Appendix H.1 (DSWM side): did state-only rlsynth data teach the dual-stream model the two
invented abilities, MagnetKey and HoverKey, *as actions*?

The protocol is the transition model's (`probe_scwm_abilities.py`), kept identical so the rows
sit side by side.

The counterfactual is the whole probe: delete the ability key from the **generated span only**,
leaving the context untouched, and measure how much worse the rollout's position error gets
(ball for MagnetKey, which pulls the ball; car for HoverKey). Ability windows have the ego press
the key somewhere in the generated span; control windows never press it. Three readings:

  * learned as an action -- ability windows about as accurate as control, and deleting the key
    hurts;
  * memorized as ambient dynamics -- accurate, but indifferent to the key;
  * never learned -- ability windows simply worse. The `paired_only` arm, which never saw
    either key pressed, must read this way.

`--control-key` (default Tab, never pressed by rlsynth) is deleted the same way: a model that
degrades under any perturbation moves on it too, and has not learned an ability.

Deviations from the physical-stack protocol, all forced: spans are matched in seconds (2 s of
context, 2 s generated: 20 + 20 states at the model's 10 Hz latent rate, which is also its
40-frame attention context in video frames); windows are classified by the EGO player's keys
(the model is conditioned on one perspective's controls); the rollout runs state-only (rlsynth
has no camera: the video stream sits at tau = 0 throughout, the absent-stream regime the mix
trained); d carries a clip-level bootstrap interval.

Rollouts are seeded per condition, so a key-deletion pair shares every noise draw and differs by
the key alone. Writes one JSON with every per-window error and the effects.

    torchrun --nproc_per_node=8 scripts/probe_dual_stream_abilities.py \\
        --index $DATA_ROOT/rolesynth/ability_magnet_duel/train.json --key MagnetKey \\
        --checkpoints paired_only=<run>/checkpoint-200000 no_video=<run>/checkpoint-200000 \\
        --output-json <dir>/magnet.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import statistics
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from data.actions import ActionTensors, stack_action_tensors
from data.physical_states import N_CARS
from dual_stream.data import create_clip_dataloader
from dual_stream.model import DualStreamModel, _find_config
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import set_up_distributed

logging.basicConfig(format="%(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

CONTEXT_SECONDS = 2.0
GENERATE_SECONDS = 2.0
#: `--cache-noise`. "none" reuses the last diffusion step's kv for the cache write instead of
#: re-running the frame at tau = 1 - noise_level -- the setting the old 200k results used
#: (paper_facts 5.17a-200k): the arms save noise_level 0, a cache write at tau = 1, which
#: joint-only mode weights never train at. "checkpoint" keeps the run's saved levels.
CACHE_NOISE_CHOICES = ("none", "checkpoint")


@contextmanager
def seeded(seed: int):
    """Run a block under a pinned global RNG, then hand the stream back untouched."""
    state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


@dataclass
class Loaded:
    model: DualStreamModel
    cfg: DictConfig
    field_names: list[str]
    valid_keys: list[str]

    @property
    def fps(self) -> int:
        """Video frames per second; the model's frame (a latent) is `temporal_downsampling` of them."""
        return int(self.model.config.fps)

    def key_column(self, key: str) -> int:
        assert key in self.valid_keys, (
            f"{key!r} is not in this checkpoint's {len(self.valid_keys)}-key vocabulary; a key "
            "the model has no column for cannot be pressed or deleted"
        )
        return self.valid_keys.index(key)


def load(path: str, device: torch.device, cache_noise: str) -> Loaded:
    checkpoint = resolve_checkpoint(path)
    config_path = _find_config(checkpoint)
    assert config_path is not None, f"no saved config beside {checkpoint}"
    cfg = OmegaConf.load(config_path)
    model = DualStreamModel.load_from_checkpoint(checkpoint, device=device)
    model.eval()
    if cache_noise == "none":
        # Both must move: `reuse_last_step` needs both None.
        model.config.noise_level = None
        model.config.state_noise_level = None
    architecture = cfg.model.architecture.config
    assert architecture.get("action_conditioning", "none") != "none", "an actionless model"
    return Loaded(
        model=model,
        cfg=cfg,
        field_names=list(model.backbone.spec.field_names),
        valid_keys=list(architecture.actions.valid_keys),
    )


def collect_windows(
    data_loader, key_col: int, n_context: int, n_per_class: int, max_batches: int, rlsynth: int
):
    """(ability, control) single-window batches, classified on the GENERATED span (video rate).

    A control window holds the key nowhere: a press in the context would still tell the model
    a pull is coming.
    """
    ability: list = []
    control: list = []
    for i, batch in enumerate(data_loader):
        if i >= max_batches or (len(ability) >= n_per_class and len(control) >= n_per_class):
            break
        assert batch.actions is not None, "this probe needs the action stream"
        held = batch.actions.key_presses[..., key_col] > 0  # (B, T), ego only
        clean = torch.isfinite(batch.physical_states).all(-1).all(-1)
        for b in range(len(batch)):
            if not bool(clean[b]):
                continue
            one = batch.slice_batch(b, b + 1)
            one.actions = _slice_actions(batch.actions, slice(b, b + 1))
            one.map_id = torch.full_like(one.slot, rlsynth)
            if bool(held[b, n_context:].any()) and len(ability) < n_per_class:
                ability.append(one)
            elif not bool(held[b].any()) and len(control) < n_per_class:
                control.append(one)
    return ability, control


def _slice_actions(actions: ActionTensors, sl: slice) -> ActionTensors:
    out = copy.copy(actions)
    out.key_presses = actions.key_presses[sl]
    out.mouse_movements = actions.mouse_movements[sl]
    out.game_mouse_sensitivity = actions.game_mouse_sensitivity[sl]
    out.batch_size = out.key_presses.shape[0]
    return out


def zero_key(actions: ActionTensors, key_col: int, n_context: int) -> ActionTensors:
    """The counterfactual: the key deleted from the generated span only (video-rate frames)."""
    out = copy.copy(actions)
    presses = actions.key_presses.clone()
    presses[:, n_context:, key_col] = 0
    out.key_presses = presses
    return out


def position_error(pred: torch.Tensor, truth: torch.Tensor, names: list[str]):
    """Per-window mean ball / mean car position L2 over the span passed in, in uu."""

    def xyz(states, entity):
        return states[..., [names.index(f"{entity}.location.{c}") for c in "xyz"]]

    truth, pred = torch.nan_to_num(truth.float()), pred.float()
    ball = (xyz(pred, "ball") - xyz(truth, "ball")).norm(dim=-1).mean(-1)
    car = torch.stack(
        [(xyz(pred, f"cars.{i}") - xyz(truth, f"cars.{i}")).norm(dim=-1) for i in range(N_CARS)]
    ).mean(0)
    return ball.tolist(), car.mean(-1).tolist()


@torch.no_grad()
def rollout_errors(
    loaded: Loaded,
    windows: list,
    actions: list[ActionTensors],
    n_ctx_latent: int,
    chunk: int,
    seed: int,
    device: torch.device,
):
    """Per-window ball / car error over the generated span of a state-only rollout."""
    model = loaded.model
    backbone = model.backbone
    ball, car = [], []
    for start in range(0, len(windows), chunk):
        part = windows[start : start + chunk]
        states = model.latent_rate(torch.cat([w.physical_states for w in part]).to(device))
        slot = torch.cat([w.slot for w in part]).to(device)
        map_id = torch.cat([w.map_id for w in part]).to(device)
        acts = stack_action_tensors(actions[start : start + chunk]).to(device)
        # The video is absent: `z` only gives the stream its shape.
        z = torch.zeros(len(part), states.shape[1], backbone.n_tokens, backbone.latent_dim)
        with seeded(seed), torch.autocast("cuda", dtype=torch.bfloat16):
            _, pred = backbone.sample_streaming(
                slot,
                z.to(device),
                states,
                n_ctx_latent,
                teacher_video=False,
                teacher_state=False,
                map_id=map_id,
                actions=acts,
                absent_video=True,
                **model._stream_kwargs(None),
            )
        b, c = position_error(pred[:, n_ctx_latent:], states[:, n_ctx_latent:], loaded.field_names)
        ball += b
        car += c
    return ball, car


# --- statistics ---


def summary(values: Sequence[float]) -> dict:
    v = [x for x in values if np.isfinite(x)]
    if not v:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    return {
        "n": len(v),
        "mean": statistics.fmean(v),
        "median": statistics.median(v),
        "p90": float(np.quantile(v, 0.9)),
    }


def ci(values: Sequence[float], alpha: float = 0.05) -> list[float]:
    v = np.array([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]


def paired_effect(a: Sequence[float], b: Sequence[float], bootstrap: int, seed: int) -> dict:
    """Mean paired difference a - b, Cohen's d of the differences, and a clip bootstrap of both;
    an interval spanning zero is reported as unresolved."""
    diffs = np.array([x - y for x, y in zip(a, b)], dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0
    out = {
        "n": int(diffs.size),
        "mean_diff": float(diffs.mean()) if diffs.size else float("nan"),
        "cohens_d": float(diffs.mean() / sd) if sd else float("nan"),
    }
    if bootstrap and diffs.size > 1:
        rng = np.random.default_rng(seed)
        means, ds = [], []
        for _ in range(bootstrap):
            draw = diffs[rng.integers(0, diffs.size, diffs.size)]
            means.append(float(draw.mean()))
            s = float(draw.std(ddof=1))
            ds.append(float(draw.mean() / s) if s else float("nan"))
        out["mean_diff_ci"] = ci(means)
        out["cohens_d_ci"] = ci(ds)
        lo, hi = out["cohens_d_ci"]
        out["resolved"] = bool(np.isfinite([lo, hi]).all() and (lo > 0.0 or hi < 0.0))
    return out


def gathered(local: list) -> list:
    if not dist.is_initialized():
        return list(local)
    buckets: list = [None] * dist.get_world_size()
    dist.all_gather_object(buckets, local)
    return [x for bucket in buckets for x in bucket]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="label=path ...")
    parser.add_argument("--index", required=True, help="an ability profile's index.json")
    parser.add_argument("--key", required=True, help="MagnetKey or HoverKey")
    parser.add_argument("--control-key", default="Tab")
    parser.add_argument("--n-per-class", type=int, default=512, help="global, across ranks")
    parser.add_argument("--max-batches", type=int, default=2000, help="per rank, scan cap")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=8, help="rollout batch")
    parser.add_argument("--clips-per-recording", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cache-noise", choices=CACHE_NOISE_CHOICES, default="none")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    # A launcher may hand the label=path list over as one quoted string.
    args.checkpoints = [c for item in args.checkpoints for c in item.split()]

    settings = set_up_distributed()
    device = torch.device("cuda", settings.device)
    logging.getLogger().setLevel(logging.INFO if settings.is_main_process else logging.WARNING)
    labeled = [c.split("=", 1) for c in args.checkpoints]
    models = [load(path, device, args.cache_noise) for _, path in labeled]
    first = models[0]
    for other in models[1:]:
        assert other.valid_keys == first.valid_keys, "arms disagree on the action vocabulary"
        assert other.field_names == first.field_names, "arms disagree on the state layout"
        assert other.fps == first.fps, "arms disagree on the frame rate"
    key_col = first.key_column(args.key)
    control_col = first.key_column(args.control_key)

    n_context = round(CONTEXT_SECONDS * first.fps)  # video frames
    window = n_context + round(GENERATE_SECONDS * first.fps)
    td = first.model.temporal_downsampling
    n_ctx_latent = n_context // td
    attention = first.model.config.attention_context
    assert attention is None or window // td <= attention, (
        f"a {window // td}-frame window exceeds the {attention}-frame attention context"
    )
    maps = list(first.cfg.dataset.maps)
    assert "rlsynth" in maps, "a model the mix never trained: no `rlsynth` arena bucket"

    data_loader = create_clip_dataloader(
        index_path=args.index,
        batch_size=args.batch_size,
        seed=args.seed + 7 * settings.rank,
        clip_length=window,
        clips_per_recording=args.clips_per_recording,
        exclude_physical_states=list(first.cfg.model.architecture.config.exclude_physical_states),
        omit_replays=False,
        action_keys=first.valid_keys,
        target_fps=first.fps,
        shuffle_buffer_size=16,
        max_concurrent_threads=1,
        num_workers=args.num_workers,
        modality="state_only",
    )
    per_rank = -(-args.n_per_class // settings.world_size)
    ability, control = collect_windows(
        data_loader, key_col, n_context, per_rank, args.max_batches, maps.index("rlsynth")
    )
    short = torch.tensor([min(len(ability), len(control)) == 0], device=device)
    if dist.is_initialized():
        dist.all_reduce(short)  # every rank raises together, or the others hang on a collective
    assert not bool(short.item()), (
        f"a rank collected no windows for {args.key}: raise --max-batches or lower --n-per-class"
    )
    logger.info(f"rank {settings.rank}: {len(ability)} ability / {len(control)} control windows")

    ability_actions = [w.actions for w in ability]
    conditions = {
        "ability": (ability, ability_actions),
        "ability_key_zeroed": (ability, [zero_key(a, key_col, n_context) for a in ability_actions]),
        "ability_control_key_zeroed": (
            ability,
            [zero_key(a, control_col, n_context) for a in ability_actions],
        ),
        "control": (control, [w.actions for w in control]),
    }
    results: dict[str, dict] = {}
    for (label, _), loaded in zip(labeled, models):
        entry: dict[str, dict] = {}
        for name, (windows, actions) in conditions.items():
            ball, car = rollout_errors(
                loaded, windows, actions, n_ctx_latent, args.chunk, args.seed, device
            )
            entry[name] = {"ball": gathered(ball), "car": gathered(car)}
        if settings.is_main_process:
            for name in list(entry):
                entry[name]["summary"] = {k: summary(entry[name][k]) for k in ("ball", "car")}
            for effect, condition in (
                ("key_zeroed_effect", "ability_key_zeroed"),
                ("control_key_zeroed_effect", "ability_control_key_zeroed"),
            ):
                entry[effect] = {
                    k: paired_effect(
                        entry[condition][k], entry["ability"][k], args.bootstrap, args.seed
                    )
                    for k in ("ball", "car")
                }
            results[label] = entry
            readout = "ball" if args.key == "MagnetKey" else "car"
            z, sham = (
                entry["key_zeroed_effect"][readout],
                entry["control_key_zeroed_effect"][readout],
            )
            logger.info(
                f"{label:16} {readout} err: ability {entry['ability']['summary'][readout]['mean']:8.1f}"
                f"  control {entry['control']['summary'][readout]['mean']:8.1f}"
                f"  key-zeroed {z['mean_diff']:+.2f} (d={z['cohens_d']:.3f})"
                f"  [{args.control_key}-zeroed d={sham['cohens_d']:.3f}]"
            )

    if settings.is_main_process:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "key": args.key,
            "control_key": args.control_key,
            "index": args.index,
            "video_fps": first.fps,
            "state_hz": first.fps // td,
            "n_context_states": n_ctx_latent,
            "n_generate_states": window // td - n_ctx_latent,
            "mode": "state_only (video absent, tau_video = 0)",
            "classified_on": "ego",
            "cache_noise": args.cache_noise,
            "bootstrap": args.bootstrap,
            "checkpoints": dict(labeled),
            "models": results,
        }
        args.output_json.write_text(json.dumps(payload, indent=2, default=float) + "\n")
        logger.info(f"Wrote {args.output_json}")
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
