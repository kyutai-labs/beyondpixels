"""Whole matches out of webdataset shards, as numpy arrays.

The one reader behind RoLeSynth's calibration: `scripts/fit_rolesynth_car.py` (car physics) and
`scripts/audit_profile_bias.py` (behaviour statistics, Table 17) read the recorded corpus and
generated shards through it alike, so a number for RoSc and a number for RoLeSynth come out of
the same parsing.

A match is chosen by its `gi_metadata.match_id`, never by recording: the corpus stores a match as
four recordings (one per player) whose physics streams are identical up to `is_local`, so a
recording-level sample counts one match up to four times. One physics member is read per match,
and the four action streams beside it. Selection is a seeded hash of the match id, so the same
`(n, seed)` always names the same matches and a smaller sample is a prefix of a larger one.

Replay frames (`is_replay` / `replay`) are dropped and the timeline compacted, as the loader's
`omit_replays` does; glitch frames (a null group, not four cars) stay, marked `valid=False`.

Members may be stored gzipped (`<key>.physics.gz`): `data.unified_dataset.open_member` reads them.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import multiprocessing as mp
import os
import tarfile
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import orjson

from data.unified_dataset import open_member, split_member_name

#: Keys kept from the action streams. In RoSc boost is LShiftKey and jump is Space: the corpus
#: bots play on the keyboard, and over 12 matches LButton/RButton were never pressed while
#: P(boost tank drops next frame | LShiftKey) = 0.30 against 0.02 with no boost key.
KEYS = ("W", "A", "S", "D", "LShiftKey", "Space", "LControlKey")
K = {k: i for i, k in enumerate(KEYS)}
#: Per-car boolean state, in this order in `Match.flags`.
FLAGS = ("is_on_ground", "is_supersonic", "is_demolished", "has_jumped", "is_dodging", "is_on_wall")
F = {f: i for i, f in enumerate(FLAGS)}


@dataclass
class Match:
    match_id: str
    ball: np.ndarray  # (T, 6) location xyz, velocity xyz
    car: np.ndarray  # (T, 4, 11) location xyz, velocity xyz, quaternion xyzw, boost [0, 1]
    flags: np.ndarray  # (T, 4, len(FLAGS)) bool
    team: np.ndarray  # (4,) team of each car; cars are in ascending player_id order
    keys: np.ndarray  # (4, T, len(KEYS)) bool, the same car order
    valid: np.ndarray  # (T,) bool
    anchors: list  # the corpus's event log (gi_metadata.anchors), [] for synthetic data

    @property
    def frames(self) -> int:
        return len(self.valid)


def select(index: str, n: int, seed: int = 0) -> list[tuple[str, str, list[dict]]]:
    """(shard path, match id, entries by player_id) of `n` matches (0 = all) of `index`."""
    with open(index) as f:
        entries = json.load(f)["entries"]
    by_match = collections.defaultdict(list)
    for e in entries:
        # A mix of generation runs reuses match ids across runs (every run starts again at
        # `synthetic-game_0001`); `mix_source` tells them apart.
        g = e["gi_metadata"]
        by_match[
            f"{g['mix_source']}/{g['match_id']}" if "mix_source" in g else g["match_id"]
        ].append(e)
    ids = sorted(by_match, key=lambda m: hashlib.sha1(f"{seed}/{m}".encode()).hexdigest())
    root = os.path.dirname(os.path.abspath(index))
    return [
        (
            os.path.join(root, by_match[m][0]["shard"]),
            m,
            sorted(by_match[m], key=lambda e: e["gi_metadata"]["player_id"]),
        )
        for m in (ids[:n] if n else ids)
    ]


def _anchors(entry: dict) -> list:
    a = entry["gi_metadata"].get("anchors") or []
    return ast.literal_eval(a) if isinstance(a, str) else a


def parse(match_id: str, physics: list[bytes], actions: list[list[bytes]], anchors: list) -> Match:
    """One physics stream plus the per-player action streams -> a `Match` (replays dropped)."""
    T = min(len(physics), *map(len, actions))
    ball = np.full((T, 6), np.nan, np.float32)
    car = np.full((T, 4, 11), np.nan, np.float32)
    flags = np.zeros((T, 4, len(FLAGS)), bool)
    keys = np.zeros((4, T, len(KEYS)), bool)
    keep = np.ones(T, bool)
    valid = np.zeros(T, bool)
    team = np.zeros(4, np.int8)
    for t in range(T):
        r = orjson.loads(physics[t])
        if r.get("is_replay") or r.get("replay"):
            keep[t] = False
            continue
        b, cars = r.get("ball"), r.get("cars")
        if b is None or cars is None or len(cars) != 4 or any(c is None for c in cars):
            continue
        valid[t] = True
        loc, vel = b["location"], b["velocity"]
        ball[t] = (loc["x"], loc["y"], loc["z"], vel["x"], vel["y"], vel["z"])
        for i, c in enumerate(sorted(cars, key=lambda c: c["player_id"])):
            loc, vel, q = c["location"], c["velocity"], c["rotation"]
            car[t, i] = (loc["x"], loc["y"], loc["z"], vel["x"], vel["y"], vel["z"],
                         q["x"], q["y"], q["z"], q["w"], c["boost_amount"])  # fmt: skip
            flags[t, i] = [bool(c[f]) for f in FLAGS]
            team[i] = c["team"]
    for s, stream in enumerate(actions):
        for t in range(T):
            pressed = orjson.loads(stream[t])["keys"]
            for k in pressed:
                j = K.get(k)
                if j is not None:
                    keys[s, t, j] = True
    if np.nanmax(car[..., 10], initial=0.0) > 2.0:  # a 0-100 tank
        car[..., 10] /= 100.0
    return Match(match_id, ball[keep], car[keep], flags[keep], team, keys[:, keep], valid[keep],
                 anchors)  # fmt: skip


def _read_shard(job: tuple[str, dict[str, list[dict]], Callable]) -> list[tuple[str, object]]:
    """Every wanted match of one shard, in one sequential pass, through `fn`."""
    shard, matches, fn = job
    owner = {e["key"]: m for m, es in matches.items() for e in es}
    buf: dict[str, dict] = collections.defaultdict(lambda: {"physics": None, "actions": {}})
    out = []
    with tarfile.open(shard) as tar:
        for member in tar:
            key, ext = split_member_name(os.path.basename(member.name))
            m = owner.get(key)
            if m is None or not member.isfile() or ext not in (".jsonl", ".physics.jsonl"):
                continue
            b = buf[m]
            if ext == ".physics.jsonl":
                if b["physics"] is None:
                    b["physics"] = open_member(tar, member).read().splitlines()
            else:
                b["actions"][key] = open_member(tar, member).read().splitlines()
            es = matches[m]
            if b["physics"] is not None and len(b["actions"]) == len(es):
                streams = [b["actions"][e["key"]] for e in es]
                out.append((m, fn(parse(m, b["physics"], streams, _anchors(es[0])))))
                del buf[m]
    missing = sorted(set(matches) - {m for m, _ in out})
    if missing:
        raise RuntimeError(f"{shard}: {len(missing)} match(es) incomplete, e.g. {missing[:3]}")
    return out


def map_matches(index: str, n: int, fn: Callable, *, seed: int = 0, workers: int = 8) -> list:
    """`fn(match)` for `n` selected matches of `index` (0 = all), in selection order.

    `fn` runs in the worker processes, so only its (small) result crosses back: a 1,000-match
    corpus sample is ~25 GB of JSON and never sits in one process."""
    chosen = select(index, n, seed)
    by_shard: dict[str, dict] = collections.defaultdict(dict)
    for shard, m, es in chosen:
        by_shard[shard][m] = es
    jobs = [(shard, ms, fn) for shard, ms in sorted(by_shard.items())]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_read_shard, jobs, chunksize=1)
    else:
        parts = [_read_shard(j) for j in jobs]
    done = dict(r for part in parts for r in part)
    return [done[m] for _, m, _ in chosen]
