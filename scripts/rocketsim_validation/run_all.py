"""Appendix G.2: RoLeSynth against RocketSim, and both against the recorded corpus. All of it.

Every step writes one json into --out; `scripts/figures/appe2_rocketsim.py` turns them into the
appendix tables. CPU only, no GPU anywhere.

    step                 output                     what it measures
    dump_consts          out_consts.json            RocketSim's RLConst
    probe_rocketsim      out_rocketsim.json         per-quantity probes, flat arena
    probe_rlsynth        out_rlsynth.json           the same probes on packages/rlsynth (v6)
    compare              out_divergence.json        four shared ball trajectories, |dp| and |dv|
    rate_control         out_rate_control.json      20 Hz vs 120 Hz, fitted vs RocketSim constants
    random_rollouts      out_random_rollouts.json   300 random ball rollouts, free vs contact
    leak_check           out_leak_check.json        how many of those the missing back wall censors
    followup             out_followup.json          jump v_z at 20 fps; turns with handbrake
    spin_check           out_spin_check.json        RocketSim's spin-dependent bounce friction
    corpus (unless --skip-corpus; needs the corpus under DATA_ROOT):
      measure_physics    out_corpus_physics.json    constants measured from 372 recorded episodes
      convention_check   out_convention.json        quaternion convention, resting heights
      floor_diag         out_floor_diag.json        the sub-frame bounce correction is unbiased

The engine-only steps take about a minute; the corpus pass extracts the `.physics.jsonl`
members of two ~40 GB tars and takes ~15 min on 32 cores.

RocketSim is an optional extra; see common.py:
    uv sync --all-packages --frozen --no-install-package launcheon --extra rocketsim

    cd <repo> && uv run --no-sync python scripts/rocketsim_validation/run_all.py --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "corpus"))

from common import write_json  # noqa: E402

CORPUS = (
    f"{os.environ.get('DATA_ROOT', 'data')}/role_multi_260605_576p_20fps_physics_train_label_v4"
)
# The validation's corpus sample: shards 00-01 (372 episodes, 3.35 M frames, 46.5 h).
DEFAULT_TARS = [f"{CORPUS}/dataset_00.tar", f"{CORPUS}/dataset_01.tar"]

ENGINE_STEPS = (
    "dump_consts",
    "probe_rocketsim",
    "probe_rlsynth",
    "compare",
    "rate_control",
    "random_rollouts",
    "leak_check",
    "followup",
    "spin_check",
)


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("rocketsim", "rlsynth", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    try:
        out["repo_commit"] = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["repo_commit"] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus-tars", nargs="*", default=DEFAULT_TARS)
    ap.add_argument("--skip-corpus", action="store_true")
    ap.add_argument("--procs", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument(
        "--stage",
        type=Path,
        default=None,
        help="where the corpus .physics.jsonl are extracted (default: <out>/corpus_stage)",
    )
    ap.add_argument("--keep-stage", action="store_true", help="keep <out>/corpus_stage")
    args = ap.parse_args()
    # launcheon renders a swept list as ONE quoted token; accept either form.
    args.corpus_tars = [t for arg in args.corpus_tars for t in arg.split()]
    args.out.mkdir(parents=True, exist_ok=True)

    timings = {}
    for name in ENGINE_STEPS:
        t0 = time.perf_counter()
        print(f"== {name}", flush=True)
        importlib.import_module(name).run(args.out)
        timings[name] = time.perf_counter() - t0

    if not args.skip_corpus:
        import convention_check
        import floor_diag
        import measure_physics

        stage = args.stage or args.out / "corpus_stage"
        t0 = time.perf_counter()
        print("== measure_physics", flush=True)
        measure_physics.main(
            [
                "--tars",
                *args.corpus_tars,
                "--stage",
                str(stage),
                "--out",
                str(args.out / "corpus_agg.pkl"),
                "--json",
                str(args.out / "out_corpus_physics.json"),
                "--procs",
                str(args.procs),
            ]
        )
        timings["measure_physics"] = time.perf_counter() - t0
        first_dir = stage / Path(args.corpus_tars[0]).name.removesuffix(".tar")
        episode = min(glob.glob(str(first_dir / "*.physics.jsonl")))
        print("== convention_check", flush=True)
        convention_check.run(args.out, Path(episode))
        print("== floor_diag", flush=True)
        floor_diag.run(str(first_dir), str(args.out / "out_floor_diag.json"), procs=args.procs)
        if args.stage is None and not args.keep_stage:
            # ~11 GB of extracted episodes; every number is already in the jsons and the pickle.
            import shutil

            shutil.rmtree(stage)

    write_json(
        args.out,
        "run_meta.json",
        {
            "versions": _versions(),
            "corpus_tars": None if args.skip_corpus else args.corpus_tars,
            "seconds": timings,
        },
    )
    print(json.dumps(timings, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
