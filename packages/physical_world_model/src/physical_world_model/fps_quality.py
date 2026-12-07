"""Comparing transition models trained at different frame rates on the same play (App F.2).

The arms of `sweeps/paper/appf2_fps.py` are trained on ONE RoLeSynth simulation per seed (a
120 Hz tick) recorded four ways, at 10 / 20 / 40 / 60 fps, so the four test splits hold the same
matches. Comparing them fairly takes three things this module owns, so the eval script and the
figure script cannot each get them slightly wrong:

1. THE FRAME CLOCK. rlsynth writes a frame on the LAST tick of its block, so frame j at `fps` sits
   at `(j + 1) / fps - 1 / sim_fps` seconds, and frame j of the 10 fps cut is byte-identical to
   frame `s * (j + 1) - 1` of an s-times faster cut, NOT to frame `s * j` (verified on v6 with
   `--sim-fps 120`). `matched_frame` and `decimation_offsets` are the only supported way to line
   two rates up.

2. ONE CLIP LIST FOR EVERY ARM, anchored on the 10 fps grid. A clip is (match, j0), j0 the 10 fps
   index of the first GENERATED frame. An arm at `fps` starts generating at
   `matched_frame(j0, 10, fps)` and is prompted with its own context before that, so every arm
   generates the same wall-clock span whatever its rate or context length, and decimating each
   rollout back to 10 fps scores every arm on the same instants against identical ground truth.

3. ONE DRIFT SPACE. Each rate trains with its own stats file (a 60 fps delta is a sixth of a
   10 fps one), so a drift normalised by the arm's own stats is not a cross-rate quantity.
   `drift_space` builds the old pipeline's `l2_drift` space (flags raw, continuous columns mapped
   to [-1, 1] by min/max, constant columns dropped) from ONE stats file for every arm.
"""

from __future__ import annotations

import json
import math
import os
import random
import tarfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data.physical_states import N_CARS

BASE_RATE = 10  # every arm is decimated to this rate before it is scored
HORIZONS_S = (1.0, 5.0, 10.0, 30.0)


# --- the frame clock -----------------------------------------------------------------------


def matched_frame(j, src_fps: int, dst_fps: int):
    """Index at `dst_fps` of the frame coinciding with frame `j` at `src_fps` (integer ratios)."""
    j = np.asarray(j)
    if dst_fps >= src_fps:
        assert dst_fps % src_fps == 0, f"{src_fps} -> {dst_fps} is not an integer ratio"
        out = (dst_fps // src_fps) * (j + 1) - 1
    else:
        assert src_fps % dst_fps == 0, f"{src_fps} -> {dst_fps} is not an integer ratio"
        step = src_fps // dst_fps
        assert np.all((j + 1) % step == 0), "frame has no counterpart at the slower rate"
        out = (j + 1) // step - 1
    return int(out) if out.ndim == 0 else out


def decimation_offsets(
    g0: int, n_frames: int, src_fps: int, dst_fps: int = BASE_RATE
) -> np.ndarray:
    """Offsets within a span of `n_frames` starting at ABSOLUTE frame `g0` that survive decimation
    to `dst_fps`. The phase is absolute (frame k survives iff (k + 1) % step == 0): a span-local
    phase would put the faster arms up to one 10 fps period late."""
    assert src_fps % dst_fps == 0, f"{src_fps} -> {dst_fps} is not an integer ratio"
    step = src_fps // dst_fps
    first = g0 + (-(g0 + 1)) % step
    offsets = np.arange(first, g0 + n_frames, step, dtype=np.int64) - g0
    assert len(offsets) and offsets[0] == 0, f"frame {g0} is not on the {dst_fps} fps grid"
    return offsets


def frames_for(seconds: float, fps: int) -> int:
    """A duration in frames at `fps`; refuses a duration that is not a whole number of frames."""
    n = seconds * fps
    assert abs(n - round(n)) < 1e-6, f"{seconds} s is not a whole number of frames at {fps} fps"
    return round(n)


def horizon_window(h: float, fps: int = BASE_RATE) -> slice:
    """The 1 s of generated play ENDING at horizon `h` seconds, in frames at `fps`."""
    return slice(frames_for(h - 1.0, fps), frames_for(h, fps))


# --- clips ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Clip:
    """`match` is (source tag, match_id): match ids restart at game_0001 in every seed-job, the
    tag (`all_normal-s1001`, the mix's shard prefix) is what makes them unique."""

    source: str
    match_id: str
    j0: int  # 10 fps index of the first generated frame

    def start_frame(self, fps: int) -> int:
        return matched_frame(self.j0, BASE_RATE, fps)

    def as_dict(self) -> dict:
        return {"source": self.source, "match_id": self.match_id, "j0": self.j0}


def _source(entry: dict) -> str:
    shard = entry["shard"]
    return shard.split("__", 1)[0] if "__" in shard else ""


def index_matches(index_path: str | Path) -> dict[tuple[str, str], dict]:
    """(source, match_id) -> {"shard", "frames", "members" (sorted by player_id)} for every
    complete single-shard match of a webdataset index."""
    entries = json.loads(Path(index_path).read_text())["entries"]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for entry in entries:
        groups[(_source(entry), entry["gi_metadata"]["match_id"])].append(entry)
    out = {}
    for key, members in groups.items():
        shards = {m["shard"] for m in members}
        if len(members) != N_CARS or len(shards) != 1:
            continue
        members.sort(key=lambda m: m["gi_metadata"]["player_id"])
        out[key] = {
            "shard": shards.pop(),
            "frames": min(int(m["frames"]) for m in members),
            "fps": round(members[0]["frames"] / members[0]["duration"]),
            "members": members,
        }
    return out


def build_clip_list(
    base_index: str | Path,
    n_clips: int,
    horizon_s: float,
    max_context_s: float,
    seed: int = 20260926,
) -> list[Clip]:
    """`n_clips` clips on distinct matches of the BASE_RATE test index, each with room for the
    longest prompt in the comparison and the whole horizon. Distinct matches keep clips
    independent for the bootstrap; the list is a pure function of (index, arguments)."""
    matches = index_matches(base_index)
    rates = {m["fps"] for m in matches.values()}
    assert rates == {BASE_RATE}, f"{base_index} is not a {BASE_RATE} fps index: {rates}"
    lo = math.ceil(max_context_s * BASE_RATE)
    keys = sorted(
        k for k, m in matches.items() if m["frames"] - frames_for(horizon_s, BASE_RATE) > lo
    )
    assert n_clips <= len(keys), f"only {len(keys)} matches long enough in {base_index}"
    rng = random.Random(seed)
    clips = []
    for key in sorted(rng.sample(keys, n_clips)):
        hi = matches[key]["frames"] - frames_for(horizon_s, BASE_RATE)
        clips.append(Clip(source=key[0], match_id=key[1], j0=rng.randrange(lo, hi)))
    return clips


def _read_members(
    shard: Path, wanted: set[str], optional: set[str] = frozenset()
) -> dict[str, bytes]:
    """The named members of one tar, in one sequential pass. Of `optional`, any that exist.
    Names are canonical (`split_member_name`): a gzipped member is found, and read, as the
    member it decompresses to."""
    from data.unified_dataset import open_member, split_member_name

    out = {}
    with tarfile.open(shard, "r") as tar:
        for member in tar:
            name = "".join(split_member_name(os.path.basename(member.name)))
            if member.isfile() and (name in wanted or name in optional):
                out[name] = open_member(tar, member).read()
                if wanted <= set(out) and (set(out) & optional):
                    break
    missing = wanted - set(out)
    assert not missing, f"{shard}: missing members {sorted(missing)[:3]}"
    return out


def parse_key_presses(blob: bytes, valid_keys: Sequence[str]) -> torch.Tensor:
    """An actions `.jsonl` -> (T, K) int32 multi-hot, as the loader builds it at native fps."""
    index = {key: i for i, key in enumerate(valid_keys)}
    lines = blob.splitlines()
    out = torch.zeros(len(lines), len(valid_keys), dtype=torch.int32)
    for t, line in enumerate(lines):
        for key in json.loads(line)["keys"]:
            if key in index:
                out[t, index[key]] = 1
    return out


def read_match(
    index_path: str | Path,
    match: dict,
    valid_keys: Sequence[str],
    exclude_physical_states: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> states (T, D_loaded) from the lowest-player_id perspective, key presses (P, T, K) in
    ascending player_id order (the loader's per-match layout)."""
    from data.physical_states import PhysicalStateSpec

    keys = [m["key"] for m in match["members"]]
    # Every spelling of the physics member (`.physics`, `.physics.gz`) reads as `.physics.jsonl`.
    spellings = {f"{keys[0]}.physics.jsonl"}
    shard = Path(index_path).parent / match["shard"]
    blobs = _read_members(shard, {f"{k}.jsonl" for k in keys}, spellings)
    found = [name for name in spellings if name in blobs]
    assert found, f"{shard}: no physics member for {keys[0]}"
    physics = found[0]
    spec = PhysicalStateSpec(tuple(exclude_physical_states))
    ego = match["members"][0]["gi_metadata"]["player_id"]
    states = spec.parse(blobs[physics].splitlines(), ego_player_id=ego)
    presses = [parse_key_presses(blobs[f"{k}.jsonl"], valid_keys) for k in keys]
    frames = min([states.shape[0]] + [p.shape[0] for p in presses])
    return states[:frames], torch.stack([p[:frames] for p in presses])


def model_inputs(wm, states: torch.Tensor, presses: torch.Tensor):
    """(G, T, D_loaded) states + (G, P, T, K) presses -> raw, valid, actions, conditioned, the
    exact transformation `PhysicalWorldModel.prepare_batch` applies to a loader batch."""
    from data.physical_states import canonicalize_quaternions

    states = states.float()
    actions = wm.route_actions(states, presses)
    conditioned = wm.slot_ranks(states) == 0
    raw = canonicalize_quaternions(states[..., wm.input_indices], wm.quat_groups)
    valid = ~raw.isnan().any(dim=-1)
    return raw, valid, actions, conditioned


# --- one drift space -----------------------------------------------------------------------


def drift_space(stats_path: str | Path, field_names: Sequence[str], flag_mask: np.ndarray):
    """(center, scale, live) for `field_names` from ONE stats file: flags raw {0, 1}, continuous
    columns to [-1, 1] by the stats min/max, stats-constant continuous columns dropped."""
    from physical_world_model.physical_state_stats import load_final

    stats, names = load_final(str(stats_path))
    index = [names.index(n) for n in field_names]
    return drift_space_from_minmax(
        stats["min"][index].double().numpy(), stats["max"][index].double().numpy(), flag_mask
    )


def drift_space_from_minmax(lo: np.ndarray, hi: np.ndarray, flag_mask: np.ndarray):
    flag = np.asarray(flag_mask, dtype=bool)
    center = np.where(flag, 0.0, (lo + hi) / 2)
    scale = np.where(flag, 1.0, np.maximum((hi - lo) / 2, 1e-6))
    live = flag | (hi > lo)
    return center, scale, live


def l2_drift(gen: np.ndarray, gt: np.ndarray, space) -> np.ndarray:
    """(..., D) pairs -> (...) mean squared error over the live columns of the drift space."""
    center, scale, live = space
    sq = ((gen - center) / scale - (gt - center) / scale) ** 2
    return sq[..., live].mean(axis=-1)


# --- statistics ----------------------------------------------------------------------------


def bootstrap_ci(values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """(mean, lo, hi): percentile bootstrap over the clip axis, NaNs dropped."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def paired_contrast(a: dict, b: dict, n_boot: int = 10_000) -> dict:
    """`a - b` over the clips both arms scored, matched by clip identity (`{clip_id: value}`)."""
    shared = sorted(set(a) & set(b))
    diff = np.array([a[k] - b[k] for k in shared])
    mean, lo, hi = bootstrap_ci(diff, n_boot=n_boot)
    return {
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "n": len(shared),
        "significant": bool(lo > 0 or hi < 0),
    }


def clip_id(clip: dict) -> str:
    return f"{clip['source']}/{clip['match_id']}@{clip['j0']}"
