"""`python3 -m rlsynth <command>`.

rlsynth gen out/ --game-profile all_normal --n 20     generate trajectories and action streams
rlsynth fit profile.json                              refit the world profile from assets.STATS + CAR_FIT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_fit(a) -> int:
    from .assets import CAR_FIT, STATS
    from .world_profile.fit import fit

    fit(STATS, CAR_FIT).save(a.out)
    print(f"fit {STATS} + {CAR_FIT} -> {a.out}", file=sys.stderr)
    return 0


def cmd_gen(a) -> int:
    from .game_profile import default_book
    from .sim.run import generate_many
    from .world_profile import variants

    book = default_book()
    if a.game_profile not in book.games:
        print(
            f"gen: unknown game profile {a.game_profile!r}; known: {', '.join(sorted(book.games))}",
            file=sys.stderr,
        )
        return 2
    # A game profile that uses an ability declares the world it needs.
    declared = book.games[a.game_profile].world_profile
    world = variants.load(a.world_profile or declared or "ground_truth")
    out = Path(a.out)
    try:
        paths = generate_many(
            str(out),
            n=a.n,
            duration_s=a.duration,
            seed0=a.seed,
            world=world,
            game_profile=a.game_profile,
            end_on_overtime=not a.play_overtime,
            fps=a.fps,
            sim_fps=a.sim_fps,
        )
    except ValueError as e:
        print(f"gen: {e}", file=sys.stderr)
        return 2
    print(f"wrote {len(paths)} trajectories to {out}/", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rlsynth", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fit", help="refit the world profile from the shipped corpus statistics")
    p.add_argument("out")
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("gen", help="generate trajectories, one action stream per car")
    p.add_argument("out")
    p.add_argument("--game-profile", required=True, help="a named roster, e.g. all_normal")
    p.add_argument("--n", type=int, default=1, help="how many trajectories")
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=1, help="first seed; increments per trajectory")
    p.add_argument(
        "--world-profile",
        default=None,
        help="ground_truth | ground_truth_magnet | ground_truth_hover. Defaults to the world the "
        "game profile declares, and to ground_truth otherwise",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=None,
        help="recording rate (default 20). Without --sim-fps the simulator also ticks at it.",
    )
    p.add_argument(
        "--sim-fps",
        type=float,
        default=None,
        help="tick the SIMULATION at this rate and write every (sim-fps/fps)-th tick, so runs "
        "that share a seed and differ only in --fps are one trajectory at several resolutions. "
        "Must be an integer multiple of --fps; 120 covers 10/20/40/60.",
    )
    p.add_argument(
        "--play-overtime",
        action="store_true",
        help="play sudden-death overtime when a match is tied at full time, instead of ending it "
        "and rolling into a fresh one",
    )
    p.set_defaults(fn=cmd_gen)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
