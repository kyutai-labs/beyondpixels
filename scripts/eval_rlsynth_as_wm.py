"""Appendix G.4: RoLeSynth as a world model, scored on the transition model's own clips and metrics.

The criticism this answers: *if a hand-written simulator already reproduces the game, why learn
one?* The only way to settle it is to put the engine through the exact evaluation the learned
transition model goes through - same clips, same context, same horizon, same recorded actions,
same metrics - and read the two rows side by side.

What "rlsynth as a world model" means here, concretely:

1. **Clips**: the transition model's own eval loader (`eval_jobs.EvalJob.state_loader`, the
   pass `eval_physical_wm_metrics.py` makes): per-match windows of the split in index order,
   states and every perspective's keys at the model's rate (10 fps for the Table 1 model; keys
   OR-pooled over the two 20 fps frames each step covers), `--context` frames of prompt and
   `--generate` frames generated. Windows with a missing frame are skipped for every generator,
   so all rows are scored on the same clips.
2. **Seed** the engine from the last prompt frame, index `context - 1`: the frame the model's
   first prediction conditions on.
3. **Step**: rlsynth integrates at its native 20 Hz (`world.DT`, the rate its constants and
   contact model were fitted at - stepping one 0.1 s tick would add integration error the
   engine was never meant to carry), so one model frame is `round(1 / (fps * DT))` engine
   ticks (2 at 10 fps) with that frame's key set held throughout. All four cars are driven by
   their recorded keys through `rlsynth.sim.behaviors.replay_keys` (rlsynth cannot run a car
   without either keys or a policy, so the engine always gets all four seats).
4. **Emit** the engine state in the model's column layout and canonicalize its quaternion signs
   continuing from the seed frame, so q / -q is never scored as an error.

The model rows: `model_ego` is the transition model as Table 1 serves it - only the ego car's
keys conditioned (the Table 1 model is trained `ego_actions_only`). `model_all` conditions all
four cars' keys, the old App. G.4 protocol (all four seats fed); for an `ego_actions_only`
model that is out of distribution, so it is reported, not headlined.

Metrics, per generator, over the generated span and at horizons given in seconds:
* `l2_drift` (+ per family): the old repo metric (`physical_world_model.metrics.drift_space`): columns mapped to the fixed bounded space (x - center) / scale from the
  model's stats file min/max, flags raw in {0, 1}, stats-constant columns dropped, mean squared
  error. Dimensionless; lower is better. The paper's "14 %" is this number.
* `position_error_{ego,others,cars,ball}` in uu and `accuracy_flags`.
* the Table 1 state metrics (`renderer_eval.state_error_metrics`) over the span.

`--calibrate` grid-searches the decoder's two gains (`replay_keys` docstring) on the given split -
pass the TRAIN index - scored by mean car position error over a short horizon, and writes the
grid and the best pair to the json. The eval then takes `--steer-gain` / `--throttle-gain`.

Runs under torchrun (one rank per GPU, the loader shards the split by rank, the engine runs in a
process pool per rank) or as a single process on CPU for a smoke test:

    torchrun --nproc_per_node=8 scripts/eval_rlsynth_as_wm.py --checkpoint <ckpt> \\
        --output-json out.json --steer-gain 0.55 --throttle-gain 0.05
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from data.physical_states import PhysicalStateSpec, canonicalize_quaternions
from physical_world_model.eval_jobs import EvalJob
from physical_world_model.model import PhysicalWorldModel, _find_config
from physical_world_model.renderer_eval import state_error_metrics
from training.checkpoints import resolve_checkpoint
from training.distributed_utils import get_distributed_settings, set_up_distributed

logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

#: Gain grid for `--calibrate`. A held key is a rate, not a
#: magnitude; 1.0 is the profile's own full rate. 0.0 is "ignore the steering keys" (if it wins,
#: binary A/D carries no usable magnitude), and negative steer gains are "A is the other way
#: round", so the grid finds the data's steering sign rather than assuming it.
STEER_GRID = (-1.0, -0.7, -0.55, -0.4, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0)
THROTTLE_GRID = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)


# ------------------------------------------------------------------ the engine side (CPU workers)

_W: dict = {}


def _init_worker(
    exclude: tuple[str, ...], key_cols: dict[str, int], profile: str, seed: int, pads: str = "ready"
):
    """Per-process engine: one 2v2 world of `replay_keys` cars, reseeded for every clip."""
    torch.set_num_threads(1)
    from rlsynth.assets import PROFILE
    from rlsynth.game_profile.model import SlotSpec, default_book
    from rlsynth.sim.behaviors.replay_keys import replay_keys
    from rlsynth.sim.match import make_match
    from rlsynth.world_profile.model import Profile

    book = default_book()
    specs = [SlotSpec(replay_keys, book=book, profile_name=profile) for _ in range(4)]
    world = make_match(Profile.load(PROFILE), specs, random.Random(seed), assign="by_team")
    spec = PhysicalStateSpec(exclude)  # the model layout: model.py builds model_spec this way
    _W.update(
        world=world,
        index={n: i for i, n in enumerate(spec.field_names)},
        spec=spec,
        pads=pads,
        key_cols=key_cols,
        seed=seed,
    )


def _quat_to_ypr(q) -> tuple[float, float, float]:
    """Inverse of rlsynth's `world.quat_from_yaw_pitch` (Z-Y-X intrinsic): (yaw, pitch, roll)."""
    x, y, z, w = q
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    return yaw, pitch, roll


def seed_world(world, state: np.ndarray, index: dict[str, int]) -> None:
    """Overwrite every field of `world` from one model-layout frame vector.

    Car slot s is engine car s: the engine car gets `player_id = s` and the slot's team, so the
    canonical (team, player_id) order the emitter sorts by is the slot order. A field the model
    layout drops keeps the engine's value. Two deliberate departures from a literal copy (both
    from the original port): a car the recording calls grounded is put ON the engine's ground
    plane (`z = CAR_Z`, `vz = 0`, the engine's own ground contract - otherwise the float32
    round-trip of 17.01 and a residual vz lift it off on the first tick), and the clocks the
    behaviour schedules read are reset (a replayed car reads none of them).
    """
    from rlsynth.sim.world import CAR_Z

    def get(name, default=None):
        i = index.get(name)
        return default if i is None else float(state[i])

    def vec(prefix, comps="xyz"):
        return [get(f"{prefix}.{c}", 0.0) for c in comps]

    world.time_remaining = get("game.time_remaining", 300.0)
    world.score = {0: int(get("game.score_blue", 0)), 1: int(get("game.score_orange", 0))}
    world.is_overtime = get("game.is_overtime", 0.0) > 0.5
    world.phase, world.phase_timer = "LIVE", 0.0
    world.tick, world.match_elapsed_s, world.since_kickoff_s = 0, 0.0, 999.0
    # The recorded state carries no pad timers. "ready" (every pad collectable, the original
    # harness) lets a car crossing a pad refill at once; "taken" (every pad respawning, the
    # longest big-pad delay) lets no car pick boost up for 10 s.
    world.pad_ready_at = [0.0 if _W.get("pads", "ready") == "ready" else 10.0] * len(
        world.pad_ready_at
    )
    world.history, world._view_cache = None, {}
    world.last_toucher = None

    b = world.ball
    b.loc, b.vel, b.ang = vec("ball.location"), vec("ball.velocity"), vec("ball.angular_velocity")
    qx, qy, qz, qw = vec("ball.rotation", "xyzw")
    b.rot = {"x": qx, "y": qy, "z": qz, "w": qw}

    for s, car in enumerate(world.cars):
        c = f"cars.{s}"
        car.player_id = s
        car.team = int(get(f"{c}.team", 0 if s < 2 else 1) > 0.5)
        car.is_local = get(f"{c}.is_local", 0.0) > 0.5
        car.attacker = get(f"{c}.attacker_player_id", -1.0)
        car.loc, car.vel = vec(f"{c}.location"), vec(f"{c}.velocity")
        car.ang_vel = vec(f"{c}.angular_velocity")
        car.yaw, car.pitch, car.roll = _quat_to_ypr(vec(f"{c}.rotation", "xyzw"))
        car.boost = get(f"{c}.boost_amount", 0.0)
        car.on_ground = get(f"{c}.is_on_ground", 1.0) > 0.5
        car.supersonic = get(f"{c}.is_supersonic", 0.0) > 0.5
        car.demolished = get(f"{c}.is_demolished", 0.0) > 0.5
        car.demo_timer = 3.0 if car.demolished else 0.0
        car.has_jumped = get(f"{c}.has_jumped", 0.0) > 0.5
        car.has_double_jumped = get(f"{c}.has_double_jumped", 0.0) > 0.5
        car.has_flip = get(f"{c}.has_flip", 1.0) > 0.5
        car.is_dodging = get(f"{c}.is_dodging", 0.0) > 0.5
        car.jump_time = get(f"{c}.jump_time", 0.0)
        car.dodge_time = get(f"{c}.dodge_time", 0.0)
        car.on_wall = get(f"{c}.is_on_wall", 0.0) > 0.5
        if car.on_ground:
            car.loc[2], car.vel[2] = CAR_Z, 0.0
        for key in ("replay_jump_held", "air_roll_dir"):
            car.state.pop(key, None)
        car.extra = {}
        # The first emitted angular velocity is differenced against this frame's own attitude.
        car._prev_att = (car.yaw, car.pitch, car.roll)


def roll_clip(job: tuple) -> np.ndarray:
    """(generate, D) engine states for one clip. `job` = (states (T, D) model layout, held
    (T, 4, n_keys) bool for the decoder's keys, context, generate, ticks per frame, gains)."""
    from rlsynth.sim.behaviors.replay_keys import set_gains, set_keys
    from rlsynth.sim.match import frame_json, step

    states, held, context, generate, ticks, (steer_gain, throttle_gain) = job
    world, index, spec = _W["world"], _W["index"], _W["spec"]
    keys = list(_W["key_cols"])
    # Reseed the engine's rng per clip so a clip's rollout does not depend on which clips the
    # worker happened to roll before it (boost drain is the only draw on this path).
    world.rng.seed(_W["seed"])
    seed_world(world, states[context - 1], index)
    for car in world.cars:
        set_gains(car, steer_gain, throttle_gain)
    out = np.empty((generate, states.shape[1]), np.float32)
    for i in range(generate):
        # Action a_t leads to frame t + 1: the model's alignment (shift_actions), so frame
        # context + i is produced by the keys recorded at frame context - 1 + i.
        frame_keys = held[context - 1 + i]
        for s, car in enumerate(world.cars):
            set_keys(car, [k for k, on in zip(keys, frame_keys[s]) if on])
        for _ in range(ticks):
            step(world, world.dt)
            world.tick += 1
        out[i] = spec._row(frame_json(world))
    return out


# ------------------------------------------------------------------ scoring


class Scores:
    """Per-generator accumulators: per-frame sums over windows (all-reduced at the end) for the
    horizon-resolved drift and position errors, and the Table 1 state metrics over the span."""

    def __init__(self, wm: PhysicalWorldModel, generate: int):
        names = wm.model_spec.field_names
        norm = wm.normalizer
        lo, hi = norm.min_abs.double().cpu(), norm.max_abs.double().cpu()
        flags = wm.flag_mask.cpu()
        self.center = torch.where(flags, torch.zeros_like(lo), (lo + hi) / 2)
        self.scale = torch.where(flags, torch.ones_like(lo), ((hi - lo) / 2).clamp_min(1e-6))
        live = flags | (hi > lo)
        self.columns = {"all": live}
        for family, cols in wm.detail_families.items():
            mask = torch.zeros_like(live)
            mask[cols] = True
            self.columns[family] = mask & live
        self.flags = flags
        self.positions = {
            entity: [names.index(f"{entity}.location.{c}") for c in "xyz"]
            for entity in ["ball"] + [f"cars.{i}" for i in range(wm.config.n_players)]
        }
        self.n_players = wm.config.n_players
        self.sums: dict[str, torch.Tensor] = {}
        self.n = torch.zeros((), dtype=torch.float64)
        self.span: dict[str, list[float]] = {}
        self.generate = generate

    def _add(self, key: str, per_frame: torch.Tensor) -> None:  # (B, T) -> sum over B
        total = per_frame.double().sum(0)
        self.sums[key] = self.sums.get(key, torch.zeros_like(total)) + total

    def update(self, pred, truth, wm, ego_slot) -> None:
        """pred, truth: (B, generate, D) raw model layout, on CPU."""
        pred, truth = pred.double(), truth.double()
        sq = ((pred - self.center) / self.scale - (truth - self.center) / self.scale) ** 2
        for family, mask in self.columns.items():
            if mask.any():
                key = "l2_drift" if family == "all" else f"l2_drift_{family}"
                self._add(key, sq[..., mask].mean(-1))
        b = pred.shape[0]
        err = {e: (pred[..., c] - truth[..., c]).norm(dim=-1) for e, c in self.positions.items()}
        cars = torch.stack([err[f"cars.{s}"] for s in range(self.n_players)], dim=-1)  # (B,T,P)
        ego = cars[torch.arange(b), :, ego_slot]
        self._add("position_error_ball", err["ball"])
        self._add("position_error_cars", cars.mean(-1))
        self._add("position_error_ego", ego)
        self._add("position_error_others", (cars.sum(-1) - ego) / (self.n_players - 1))
        correct = (pred > 0.5) == (truth > 0.5)
        self._add("accuracy_flags", correct[..., self.flags].double().mean(-1))
        self.n += b
        for key, value in state_error_metrics(pred.float(), truth.float(), wm, ego_slot).items():
            self.span.setdefault(f"table1/{key}", []).append(float(value) * b)
        self.span.setdefault("_windows", []).append(float(b))

    def compute(self, fps: float, horizons_s: list[float]) -> dict:
        keys = sorted(self.sums)
        stacked = torch.stack([self.sums[k] for k in keys])  # (K, T)
        table = {k: torch.tensor(sum(v)) for k, v in self.span.items()}
        n = self.n.clone()
        if dist.is_initialized():
            stacked, n = stacked.cuda(), n.cuda()
            dist.all_reduce(stacked)
            dist.all_reduce(n)
            for k in sorted(table):
                t = table[k].double().cuda()
                dist.all_reduce(t)
                table[k] = t
            stacked, n = stacked.cpu(), n.cpu()
        per_frame = stacked / n
        out: dict = {"windows": int(n.item()), "span": {}, "at_horizon": {}, "per_frame": {}}
        for i, key in enumerate(keys):
            out["span"][key] = float(per_frame[i].mean())
            out["per_frame"][key] = [float(x) for x in per_frame[i]]
            out["at_horizon"][key] = {
                f"{h:g}s": float(per_frame[i][min(self.generate, max(1, round(h * fps))) - 1])
                for h in horizons_s
                if round(h * fps) <= self.generate
            }
        windows = float(table.pop("_windows"))
        out["span"].update({k: float(v) / windows for k, v in table.items()})
        return out


# ------------------------------------------------------------------ main


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", required=True, help="transition model checkpoint dir")
    ap.add_argument("--output-json", required=True)
    ap.add_argument(
        "--index", default=None, help="split to score (default: the checkpoint's test split)"
    )
    ap.add_argument("--context", type=int, default=None, help="prompt frames (default: train cfg)")
    ap.add_argument(
        "--generate", type=int, default=300, help="generated frames (300 = 30 s at 10 fps)"
    )
    ap.add_argument("--max-windows", type=int, default=384, help="global cap on scored windows")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steer-gain", type=float, default=1.0)
    ap.add_argument("--throttle-gain", type=float, default=1.0)
    ap.add_argument(
        "--gains-from",
        default=None,
        help="a --calibrate output json: its best gains replace --steer-gain/--throttle-gain",
    )
    ap.add_argument("--player-profile", default="normal", help="whose knobs the decoder uses")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pads", choices=("ready", "taken"), default="ready", help="seeded pad state")
    ap.add_argument("--workers", type=int, default=None, help="engine processes per rank")
    ap.add_argument("--horizons-s", default="0.1,1,2,5,10,20,30")
    ap.add_argument(
        "--calibrate",
        nargs="?",
        const=True,
        default=False,
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        help="grid-search the gains and exit (a bare flag, or launcheon's `--calibrate True`)",
    )
    ap.add_argument("--calibrate-generate", type=int, default=20, help="2 s at 10 fps")
    ap.add_argument("--no-model", action="store_true", help="engine rows only (smoke tests)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.gains_from is not None and not args.calibrate:
        best = json.loads(Path(args.gains_from).read_text())["best"]
        args.steer_gain, args.throttle_gain = best["steer_gain"], best["throttle_gain"]
        logger.info(f"gains from {args.gains_from}: {best}")
    if "LOCAL_RANK" in os.environ and torch.cuda.is_available():
        settings = set_up_distributed()
        device = torch.device("cuda", settings.device)
    else:
        settings, device = get_distributed_settings(), torch.device("cpu")
    if not settings.is_main_process:
        logger.setLevel(logging.WARNING)

    ckpt = resolve_checkpoint(args.checkpoint)  # a run dir, checkpoint dir/file or W&B URL
    config_path = _find_config(ckpt)
    assert config_path is not None, f"no {PhysicalWorldModel.CONFIG_FILENAME} above {ckpt}"
    train_cfg = OmegaConf.load(config_path)
    defaults = OmegaConf.load(
        Path(__file__).resolve().parents[1]
        / "packages/training/config/train_physical_world_model.yaml"
    )
    train_cfg.metrics = OmegaConf.merge(defaults.metrics, train_cfg.metrics)
    wm = PhysicalWorldModel.load_from_checkpoint(str(ckpt), device=device).eval()
    fps = float(wm.config.fps)

    from rlsynth.sim.behaviors.replay_keys import DRIVING_KEYS
    from rlsynth.sim.world import DT

    ticks = round(1.0 / (fps * DT))
    assert abs(ticks * DT * fps - 1.0) < 1e-6, f"{fps} fps is not a whole number of {DT} s ticks"
    context = args.context or int(train_cfg.metrics.rollout_context)
    generate = args.calibrate_generate if args.calibrate else args.generate
    train_cfg.metrics.rollout_context, train_cfg.metrics.rollout_generate = context, generate
    valid_keys = list(train_cfg.dataset.actions.valid_keys)
    key_cols = {k: valid_keys.index(k) for k in DRIVING_KEYS if k in valid_keys}

    model_exclude = (*wm.config.exclude_physical_states, "cars.player_id")
    assert PhysicalStateSpec(model_exclude).field_names == list(wm.model_spec.field_names)
    job = EvalJob(
        config=SimpleNamespace(test_index=args.index, checkpoint=str(ckpt), output_dir=None),
        train_cfg=train_cfg,
        wm=wm,
        settings=settings,
        device=device,
        train_steps=0,
    )
    logger.info(
        f"{job.test_index}: {context} + {generate} frames at {fps:g} fps, {ticks} engine ticks/frame"
    )

    if args.calibrate:
        variants = {f"{s}:{t}": (s, t) for s in STEER_GRID for t in THROTTLE_GRID}
    else:
        variants = {
            "rlsynth": (args.steer_gain, args.throttle_gain),
            "rlsynth_gains_1": (1.0, 1.0),
        }
    generators = list(variants) + (
        [] if args.calibrate or args.no_model else ["model_ego", "model_all"]
    )
    scores = {g: Scores(wm, generate) for g in generators}
    car_err = {v: torch.zeros(2, dtype=torch.float64) for v in variants}  # calibration: sum, n

    per_rank = -(-args.max_windows // settings.world_size)
    workers = args.workers or max(
        1, min(16, (os.cpu_count() or 2) // max(1, torch.cuda.device_count() or 1) - 2)
    )
    pool = ProcessPoolExecutor(
        workers,
        initializer=_init_worker,
        initargs=(model_exclude, key_cols, args.player_profile, args.seed, args.pads),
    )
    taken, start = 0, time.perf_counter()
    for batch, _ in job.state_loader(args.batch_size):
        raw, valid, actions = wm.prepare_batch(batch.to(device))
        keep = valid.all(dim=1)  # the engine cannot be seeded from a missing frame
        keep &= torch.cumsum(keep.long(), 0) <= per_rank - taken
        if not keep.any():
            if taken >= per_rank:
                break
            continue
        ego_slot = (wm.slot_ranks(batch.physical_states.float().to(device)) == 0).long().argmax(-1)
        raw, valid, actions, ego_slot = raw[keep], valid[keep], actions[keep], ego_slot[keep]
        taken += int(keep.sum())
        span = slice(context, context + generate)
        truth = raw[:, span].float().cpu()
        ego_cpu = ego_slot.cpu()

        if "model_ego" in scores:
            everyone = torch.ones(len(raw), wm.config.n_players, dtype=torch.bool, device=device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                pred_ego = wm.rollout_states(
                    raw, valid, actions, context, conditioned=wm._ego_conditioned[keep]
                )
                pred_all = wm.rollout_states(raw, valid, actions, context, conditioned=everyone)
            scores["model_ego"].update(pred_ego[:, span].float().cpu(), truth, wm, ego_cpu)
            scores["model_all"].update(pred_all[:, span].float().cpu(), truth, wm, ego_cpu)

        states_np = raw.float().cpu().numpy()
        held = (actions[..., list(key_cols.values())] > 0.5).cpu().numpy()  # (B, T, P, n_keys)
        for name, gains in variants.items():
            jobs = [
                (states_np[i], held[i], context, generate, ticks, gains)
                for i in range(len(states_np))
            ]
            gen = torch.from_numpy(np.stack(list(pool.map(roll_clip, jobs))))
            # Continue the quaternion canonicalization from the seed frame (the engine rebuilds
            # its quaternions from yaw/pitch/roll every tick, so their signs are its own).
            seed = raw[:, context - 1 : context].float().cpu()
            gen = canonicalize_quaternions(torch.cat([seed, gen], 1), wm.quat_groups)[:, 1:]
            if args.calibrate:
                cars = [scores[name].positions[f"cars.{s}"] for s in range(wm.config.n_players)]
                err = torch.stack([(gen[..., c] - truth[..., c]).norm(dim=-1) for c in cars]).mean(
                    dim=(0, 2)
                )
                car_err[name] += torch.tensor([err.double().sum().item(), len(err)])
            else:
                scores[name].update(gen, truth, wm, ego_cpu)
        logger.info(
            f"{taken}/{per_rank} windows on this rank, {(time.perf_counter() - start) / 60:.1f} min"
        )
        if taken >= per_rank:
            break
    pool.shutdown()

    horizons = [float(h) for h in args.horizons_s.split(",")]
    meta = {
        "checkpoint": str(ckpt),
        "index": job.test_index,
        "fps": fps,
        "context": context,
        "generate": generate,
        "engine_ticks_per_frame": ticks,
        "player_profile": args.player_profile,
        "pads": args.pads,
        "world_size": settings.world_size,
    }
    if args.calibrate:
        names = sorted(car_err)
        stacked = torch.stack([car_err[n] for n in names])
        if dist.is_initialized():
            stacked = stacked.cuda()
            dist.all_reduce(stacked)
            stacked = stacked.cpu()
        grid = {n: float(s / max(c, 1.0)) for n, (s, c) in zip(names, stacked.tolist())}
        best = min(grid, key=grid.get)
        steer, throttle = (float(x) for x in best.split(":"))
        result = {
            **meta,
            "windows": int(stacked[0, 1].item()),
            "car_position_error_uu": grid,
            "best": {
                "steer_gain": steer,
                "throttle_gain": throttle,
                "car_position_error_uu": grid[best],
            },
        }
    else:
        rows = {g: scores[g].compute(fps, horizons) for g in generators}
        result = {
            **meta,
            "gains": {
                "steer_gain": args.steer_gain,
                "throttle_gain": args.throttle_gain,
                "from": args.gains_from,
            },
            "generators": rows,
        }
        if "model_ego" in rows:
            m, r = rows["model_ego"]["span"]["l2_drift"], rows["rlsynth"]["span"]["l2_drift"]
            result["headline"] = {
                "l2_drift_model_ego": m,
                "l2_drift_rlsynth": r,
                # The paper's "14 % less accurate" (0.2277 vs 0.1946): the model's error is this
                # fraction lower than the engine's; the engine's is `rlsynth_higher_by_rel` higher.
                "model_lower_by_rel": (r - m) / r,
                "rlsynth_higher_by_rel": (r - m) / m,
            }
    if settings.is_main_process:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(result, indent=1))
        logger.info(f"wrote {args.output_json}")
        if args.calibrate:
            logger.info(f"best gains: {result['best']}")
        else:
            for g, row in result["generators"].items():
                logger.info(
                    f"{g:>16}: l2_drift {row['span']['l2_drift']:.4f}, ego {row['span']['position_error_ego']:.0f} uu, ball {row['span']['position_error_ball']:.0f} uu"
                )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
