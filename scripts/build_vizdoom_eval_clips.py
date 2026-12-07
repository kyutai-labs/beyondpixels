"""A fixed eval clip list for a ViZDoom split (the counterpart of build_eval_clips.py, whose replay
of the paper's random draw is Rocket-Science specific): `per_episode` windows of `num_frames`
per episode, evenly spaced over the episode, starts on even frames (whole latent groups). With the
60 test episodes and 4 windows each it is 240 clips, the paper's count.

    python scripts/build_vizdoom_eval_clips.py --index <split>/index.json --output <file>.json \
        [--num-frames 320] [--per-episode 4]

Pass the output to an eval as `--clips <file>.json` (neural_renderer.metrics.load_clips): the
protocol's dataset.test_webdataset_index must be this --index.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--num-frames", type=int, default=320, help="rollout_context + rollout_generate")
    p.add_argument("--per-episode", type=int, default=4)
    p.add_argument(
        "--total",
        type=int,
        default=None,
        help="exactly this many clips: per-episode windows "
        "spread as evenly as possible (the first total %% n episodes get one more). The evals deal "
        "whole batches of 3 to every rank, so the count must divide by 3 x world size (240 = 24 x 10)",
    )
    a = p.parse_args()
    entries = sorted(json.loads(Path(a.index).read_text())["entries"], key=lambda e: e["key"])
    clips = []
    entries = [e for e in entries if e["frames"] >= a.num_frames]
    for j, e in enumerate(entries):
        last = e["frames"] - a.num_frames
        k = a.per_episode
        if a.total is not None:
            k = a.total // len(entries) + (j < a.total % len(entries))
        starts = [round(last * i / max(1, k - 1)) // 2 * 2 for i in range(k)] if k > 1 else [0]
        clips += [[e["key"], s] for s in starts]
    out = {"index": str(a.index), "num_frames": a.num_frames, "clips": clips}
    Path(a.output).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(clips)} clips of {a.num_frames} frames from {len(entries)} episodes -> {a.output}")


if __name__ == "__main__":
    main()
