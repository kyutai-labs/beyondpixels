"""Figure 5, middle-bottom: does car slot 0's overridden input change whether it rushes the ball?

Reads the three `dump_e1_rollouts.py` variants (recorded / none / reverse) produced by
`sweeps/paper/fig4_counterfactual.py`, all rolled from the SAME frozen kickoff bank (the override
only touches actions, never clip selection or ground truth), and reports, for car slot 0 only:

  * committed (%): audit_profile_bias.COMMIT_UU test -- >= 400 uu displacement toward the kickoff
    centre within the first 2 s (COMMIT_F=40 frames) of the generated span.
  * distance gained toward the ball in 2 s (uu).

Per-kickoff results are paired across the three variants (same clip, same index), so the
difference recorded-minus-zero and recorded-minus-reverse is a genuine paired comparison, and CIs
use the same bootstrap resample of kickoff indices for all three (95%, 200 resamples).

`--source gt` scores the RECORDED CONTINUATION of the very same clips instead of the generated
one. That is the "habit in the data" reference: the same >= 400 uu / 2 s test, no model
anywhere in it, on the clips the models are judged on. It is identical across the three variants
by construction (the override touches actions, never ground truth), so read it once.

`--seats all` pools all four seats rather than car slot 0 alone. Only meaningful for `--source
gt`: for a rollout, seats 1-3 are cars whose keys were replayed from their own recording, and
scoring those as evidence of a habit would be wrong. The flag therefore refuses to pool seats on
a generated source.

WITH MORE THAN ONE SAMPLE PER CLIP the rows are averaged WITHIN a clip before the bootstrap, so
the resample is over clips and the second draw buys precision rather than fake independence.

    python3 scripts/e1_input_matters.py --root <dir> --variant recorded=recorded \
        --variant none=none --variant reverse=reverse --out-json <dir>/results.json

The paper's 43 / 25 / 0 % (original / none / reverse) is `committed` per variant; `--out-json`
writes every number printed (point estimate and 95% CI) for scripts/figures/fig4.py.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_profile_bias import COMMIT_F, COMMIT_UU, kickoff_mask, kickoff_starts

from physical_world_model.viz import FieldIndices


def _clip_rows(dump_dir: Path, source: str = "gen", seats: tuple[int, ...] = (0,)):
    """One rollouts dir -> per-clip (committed: bool, gained_2s: uu), kickoff-only.

    The anchoring guarantees the kickoff sits at generated frame 0, so this takes exactly that
    one per clip (there can be a second, later kickoff after a goal; those are not the anchored
    one and are dropped).

    Rows carrying more than one sample of the same clip are averaged per clip by the caller;
    this returns the clip key alongside so it can.
    """
    files = sorted(dump_dir.glob("rollouts_rank*.npz"))
    if not files:
        sys.exit(f"no rollouts_rank*.npz under {dump_dir}")
    committed, gained, clip_key = [], [], []
    idx = None
    for f in files:
        d = np.load(f, allow_pickle=False)
        if idx is None:
            idx = FieldIndices([str(n) for n in d["field_names"]], n_players=4)
        states = d[source]
        # Rows are written grouped by sample: [sample 0's clips..., sample 1's clips...]. The
        # clip a row belongs to is therefore its position within its own sample's block.
        n_clips = states.shape[0] // _n_samples(d)
        # The ball is ground truth under `gt` and generated under `gen`; the kickoff test must
        # read the ball of the SAME stream it reads the car from, or it dates the kickoff off one
        # world and measures the rush in another.
        for row, clip in enumerate(states):  # (T, D)
            ball = clip[:, idx.ball["location"][:2]]
            ball_v = clip[:, idx.ball["velocity"][:2]]
            starts = kickoff_starts(kickoff_mask(ball, ball_v))
            starts = starts[starts == 0]  # the anchored kickoff only
            if len(starts) == 0 or COMMIT_F >= clip.shape[0]:
                continue
            for seat in seats:
                loc = clip[:, idx.cars[seat]["location"][:2]]
                d0 = float(np.hypot(loc[0, 0], loc[0, 1]))
                dt = np.hypot(loc[: COMMIT_F + 1, 0], loc[: COMMIT_F + 1, 1])
                g = d0 - dt  # (COMMIT_F+1,) displacement toward centre
                committed.append(bool(g.max() > COMMIT_UU))
                gained.append(float(g[COMMIT_F]))
                # One clip contributes one bootstrap unit per seat, across all its samples.
                clip_key.append(f"{f.name}:{row % n_clips}:{seat}")
    return (
        np.array(committed, bool),
        np.array(gained, np.float32),
        np.array(clip_key, dtype=object),
    )


def _n_samples(d) -> int:
    return int(d["sample"].max()) + 1 if "sample" in d.files else 1


def _fold_samples(committed, gained, clip_key):
    """Average repeated samples of one clip into one row, so the bootstrap resamples clips."""
    if len(set(clip_key.tolist())) == len(clip_key):
        return committed.astype(np.float32), gained
    order, c_out, g_out = [], [], []
    seen: dict = {}
    for i, k in enumerate(clip_key):
        seen.setdefault(k, []).append(i)
        if len(seen[k]) == 1:
            order.append(k)
    for k in order:
        rows = seen[k]
        c_out.append(float(np.mean(committed[rows])))
        g_out.append(float(np.mean(gained[rows])))
    return np.array(c_out, np.float32), np.array(g_out, np.float32)


def _bootstrap_ci(values, n_boot, seed, stat=np.mean, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = stat(values[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--variant", action="append", required=True, metavar="name=reldir")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument(
        "--source",
        choices=("gen", "gt"),
        default="gen",
        help="gen: the model's rollout. gt: the recorded continuation of the same "
        "clips -- the no-model reference, the habit in the data.",
    )
    parser.add_argument(
        "--seats",
        default="0",
        help="'0' (the overridden car) or 'all' (all four; --source gt only)",
    )
    parser.add_argument("--label", default=None, help="recorded in --out-json as `label`")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="also write the table (and the paired differences) here",
    )
    args = parser.parse_args()

    seats = (0, 1, 2, 3) if args.seats == "all" else tuple(int(s) for s in args.seats.split(","))
    if seats != (0,) and args.source != "gt":
        # A car whose keys were replayed from its own recording is not evidence of bias.
        sys.exit("--seats beyond the overridden car is only meaningful with --source gt")

    # Several `name=dir` per --variant value, whitespace-separated, is the same as repeating it
    # (a launcheon sweep passes one string per argument). An absolute dir ignores --root.
    variants = dict(part.split("=", 1) for v in args.variant for part in v.split())
    per_variant = {
        name: _fold_samples(*_clip_rows(args.root / reldir, args.source, seats))
        for name, reldir in variants.items()
    }

    n = {name: len(c) for name, (c, _) in per_variant.items()}
    if len(set(n.values())) != 1:
        print(f"WARNING: clip counts differ across variants, pairing is off: {n}", file=sys.stderr)

    results: dict = {
        "label": args.label,
        "source": args.source,
        "seats": args.seats,
        "bootstrap": args.bootstrap,
        "variants": {},
        "paired": {},
    }
    print(f"source={args.source} seats={args.seats} bootstrap={args.bootstrap}")
    print(f"{'variant':10} {'n':>5} {'committed %':>20} {'gained@2s uu':>22}")
    for name, (committed, gained) in per_variant.items():
        c_lo, c_hi = _bootstrap_ci(
            committed.astype(np.float32), args.bootstrap, args.bootstrap_seed
        )
        g_lo, g_hi = _bootstrap_ci(gained, args.bootstrap, args.bootstrap_seed)
        results["variants"][name] = {
            "n": len(committed),
            "committed": float(committed.mean()),
            "committed_ci95": [c_lo, c_hi],
            "gained_2s_uu": float(gained.mean()),
            "gained_2s_uu_ci95": [g_lo, g_hi],
        }
        print(
            f"{name:10} {len(committed):5d} "
            f"{100 * committed.mean():6.1f}  [{100 * c_lo:5.1f}, {100 * c_hi:5.1f}]     "
            f"{gained.mean():7.1f}  [{g_lo:7.1f}, {g_hi:7.1f}]"
        )

    if "recorded" in per_variant:
        base_c, base_g = per_variant["recorded"]
        for name, (c, g) in per_variant.items():
            if name == "recorded" or len(c) != len(base_c):
                continue
            diff_c = base_c.astype(np.float32) - c.astype(np.float32)
            diff_g = base_g - g
            dc_lo, dc_hi = _bootstrap_ci(diff_c, args.bootstrap, args.bootstrap_seed)
            dg_lo, dg_hi = _bootstrap_ci(diff_g, args.bootstrap, args.bootstrap_seed)
            results["paired"][f"recorded-{name}"] = {
                "committed": float(diff_c.mean()),
                "committed_ci95": [dc_lo, dc_hi],
                "gained_2s_uu": float(diff_g.mean()),
                "gained_2s_uu_ci95": [dg_lo, dg_hi],
            }
            print(
                f"recorded - {name}: committed {100 * diff_c.mean():+.1f} pt "
                f"[{100 * dc_lo:+.1f}, {100 * dc_hi:+.1f}], "
                f"gained {diff_g.mean():+.1f} uu [{dg_lo:+.1f}, {dg_hi:+.1f}]"
            )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
