"""Running the simulator: a world and a game profile -> frames and action streams -> `.jsonl`.

Every run is a pure function of its seed, and every frame handed back conforms to the schema:
`generate_run` validates the first frame, the last and a random sample in between, and raises
rather than write a file a loader will choke on later.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence

from .. import ENGINE
from ..game_profile.model import default_book
from ..schema.spec import SOCCAR
from .actions import ABILITY_KEYS, KEYS, write_actions
from .behaviors import resolve
from .match import frame_json, make_match, step

#: The full press vocabulary, in the order a stream should list it: the 19 real keys, then the
#: ability keys. Only used to make the union of a stride's presses deterministic.
KEY_ORDER: tuple[str, ...] = KEYS + tuple(ABILITY_KEYS.values())

#: How many frames from the middle of a run to spot-check, on top of the first and the last.
VALIDATE_SAMPLE = 20

#: Behaviour names that are *abilities* rather than playing styles: a world profile has to declare
#: them.
ABILITY_BEHAVIORS = frozenset({"magnet", "hover"})


def _validate(frames: Sequence[dict], rng) -> None:
    """Check the first frame, the last frame, and ~VALIDATE_SAMPLE random frames in between."""
    if not frames:
        return
    idxs = {0, len(frames) - 1}
    if len(frames) > 2:
        k = min(VALIDATE_SAMPLE, len(frames) - 2)
        idxs.update(rng.sample(range(1, len(frames) - 1), k))
    errs: list[str] = []
    for i in sorted(idxs):
        errs.extend(SOCCAR.validate_frame(frames[i], where=f"frame[{i}]"))
    if errs:
        shown = "\n  ".join(errs[:40])
        more = f"\n  ... and {len(errs) - 40} more" if len(errs) > 40 else ""
        raise ValueError(
            f"generated frames do not conform to the schema ({len(errs)} problem(s)):\n"
            f"  {shown}{more}"
        )


def _rates(fps: float | None, sim_fps: float | None) -> tuple[float, float, int]:
    """(`sim_dt`, `rec_dt`, `stride`) from the recording rate and the simulation tick rate.

    `sim_fps` is what makes the two SEPARABLE: with it, the simulation always advances at
    `1/sim_fps` and a frame is written every `stride` ticks, so two runs that differ only in `fps`
    are the *same trajectory* observed at two resolutions -- identical rng stream, identical
    physics, identical decisions -- rather than two different simulations of the same profile.
    Without it (`sim_fps is None`) the tick length IS the frame interval.

    The stride has to be an exact integer, or "every k-th tick" would drift against the clock.
    """
    rec_dt = 1.0 / fps if fps else SOCCAR.dt
    if not sim_fps:
        return rec_dt, rec_dt, 1
    sim_dt = 1.0 / sim_fps
    stride = round(rec_dt / sim_dt)
    if stride < 1 or abs(stride * sim_dt - rec_dt) > 1e-9:
        raise ValueError(
            f"sim_fps={sim_fps} does not divide the recording rate {1.0 / rec_dt:g} fps evenly "
            f"(stride would be {rec_dt / sim_dt:.6f}); pick a sim_fps that is an integer multiple "
            "of every fps you intend to record at (120 covers 10/20/40/60)"
        )
    return sim_dt, rec_dt, stride


def generate_run(
    world,
    game_profile: str,
    *,
    duration_s: float,
    seed: int,
    end_on_overtime: bool = True,
    fps: float | None = None,
    sim_fps: float | None = None,
) -> tuple[dict, list[dict], dict[int, list[list[str]]]]:
    """Simulate `duration_s` seconds of one match of `game_profile` in `world` (a
    `variants.WorldProfile`): returns `(meta, frames, actions)`.

    `actions` and the meta's roster are keyed by **canonical slot** -- cars sorted by
    `(team, player_id)` -- not by creation order: `make_match` shuffles team/spawn assignments,
    while the canonical order is the one every consumer of a frame uses (`order_cars` in
    `physical_world_model`).
    """
    game = default_book().games[game_profile]
    names = list(game.roster)
    for name in names:
        # Before a single frame is simulated, so `ground_truth` output never holds magnet physics.
        if name in ABILITY_BEHAVIORS:
            world.require_ability(name)
    n_cars = len(names)
    rng = random.Random(seed)
    w = make_match(
        world.profile,
        [resolve(n) for n in names],
        rng,
        end_on_overtime=end_on_overtime,
        assign=game.assign,
    )

    # Cars are appended in roster order, so index i names car i.
    label_by_player = {c.player_id: names[i] for i, c in enumerate(w.cars)}
    canonical = sorted(w.cars, key=lambda c: (c.team, c.player_id))
    roster = [
        {
            "slot": s,
            "player_id": c.player_id,
            "team": c.team,
            "behavior": label_by_player[c.player_id],
        }
        for s, c in enumerate(canonical)
    ]
    slot_of = {c.player_id: s for s, c in enumerate(canonical)}

    # fps is a parameter: the simulator INTEGRATES at the requested dt, so there is no resampling
    # and no interpolation anywhere -- every frame still lands exactly on a tick. With `sim_fps`
    # the tick length is pinned to 1/sim_fps and only every `stride`-th tick is written out, which
    # is the difference between "the same profile at another frame rate" and "the same trajectory
    # at another resolution": see `_rates`.
    dt, rec_dt, stride = _rates(fps, sim_fps)
    w.dt = dt
    frames: list[dict] = []
    # One action stream per canonical slot, matching the real dataset's one-recording-per-player
    # layout. Collected every tick from `car.action`, which `_apply_drive` has just written.
    actions: dict[int, list[list[str]]] = {i: [] for i in range(n_cars)}
    # Presses seen since the last written frame. At stride k the frame's action is the UNION over
    # the k ticks it covers -- "what was held during this frame interval". Taking only the sampled
    # tick would silently drop presses that happened between frames.
    #
    # At stride 1 the tick's own press list is written as it stands, so a run without `sim_fps`
    # is byte-identical to the v6 engine's (the paper's data), key order included.
    held: dict[int, set[str]] = {i: set() for i in range(n_cars)}
    for tick in range(int(duration_s / dt)):
        step(w, dt)
        w.tick += 1
        if stride == 1:
            frames.append(frame_json(w))
        for c in w.cars:
            # A car rebuilt by match rollover keeps its player_id, so the slot mapping holds; a
            # behaviour that never calls _apply_drive (a demolished car, a bespoke ability that
            # bypasses it) records an empty press set, which is the truth for that tick.
            if stride == 1:
                actions[slot_of[c.player_id]].append(getattr(c, "action", []) or [])
            else:
                held[slot_of[c.player_id]].update(getattr(c, "action", []) or [])
            c.action = []
        if stride == 1 or (tick + 1) % stride:
            continue
        frames.append(frame_json(w))
        for slot, keys in held.items():
            # Vocabulary order first, then anything an ability invented, so the stream's key order
            # is stable rather than set-iteration order.
            actions[slot].append(
                [k for k in KEY_ORDER if k in keys] + sorted(keys - set(KEY_ORDER))
            )
            keys.clear()

    # A separate rng so which frames get spot-checked never perturbs the simulation itself.
    _validate(frames, random.Random(seed ^ 0x5A17))
    meta = {
        "engine": ENGINE,
        "seed": seed,
        "duration_s": duration_s,
        "n_cars": n_cars,
        "dt": rec_dt,
        # The vocabulary these streams were written against. An ability world emits the two
        # invented keys, which only rocket_league_v3_abilities declares; every other world is
        # pure v2. Recording which one it is means a consumer never has to guess from the world
        # name, and a shard says for itself whether it needs the wider config.
        "action_space": "rocket_league_v3_abilities" if world.abilities else "rocket_league_v2",
        "fps": round(1.0 / rec_dt, 6),
        # The tick the physics and the behaviours actually ran at, and how many of those ticks
        # one written frame covers. At stride 1 these say "recorded at its own tick rate"; a
        # consumer comparing two runs can tell from these alone whether they are the same
        # trajectory at two resolutions or two different simulations.
        "sim_fps": round(1.0 / dt, 6),
        "sim_stride": stride,
        "end_on_overtime": end_on_overtime,
        "world_profile": world.name,
        "game_profile": game_profile,
        "abilities": list(world.abilities),
        "roster": roster,
    }
    return meta, frames, actions


def write_jsonl(frames: Sequence[dict], path: str, meta: dict) -> None:
    """One JSON object per line, after a `{"meta": ...}` header line (readers skip any line
    without a `cars` key)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        f.writelines(json.dumps(fr) + "\n" for fr in frames)


def generate_many(
    out_dir: str,
    *,
    world,
    game_profile: str,
    n: int,
    duration_s: float,
    seed0: int = 1,
    end_on_overtime: bool = True,
    fps: float | None = None,
    sim_fps: float | None = None,
) -> list[str]:
    """Generate `n` games into `out_dir`: `game_<seed>.jsonl` and one
    `game_<seed>.s<slot>.actions.jsonl` per car. Returns the trajectory paths, in order.

    Seeds run `seed0, seed0+1, ...`, so a batch is reproducible and extendable: asking for more
    games later with the same `seed0` regenerates the same first `n` and adds new ones after.
    """
    os.makedirs(out_dir, exist_ok=True)
    width = max(4, len(str(seed0 + n - 1)) if n else 4)
    paths: list[str] = []
    for seed in range(seed0, seed0 + n):
        meta, frames, actions = generate_run(
            world,
            game_profile,
            duration_s=duration_s,
            seed=seed,
            end_on_overtime=end_on_overtime,
            fps=fps,
            sim_fps=sim_fps,
        )
        stem = f"game_{seed:0{width}d}"
        path = os.path.join(out_dir, f"{stem}.jsonl")
        write_jsonl(frames, path, meta=meta)
        write_actions(
            actions, lambda slot, stem=stem: os.path.join(out_dir, f"{stem}.s{slot}.actions.jsonl")
        )
        paths.append(path)
    return paths
