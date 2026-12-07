"""Split a recording corpus by match into two disjoint index files, for the DSWM supervision
sweep (sweeps/paper/supervision_sweep.py): the matches whose hash falls below `x` go to `lo/`,
the rest to `hi/`. All 4 perspectives of a match land on the same side, so no match is seen as
two different modalities.

Each side is a directory with its own index.json and a symlink to every shard of the source
(the loader resolves shards next to its index and skips keys the index does not list). The
latent store is keyed by shard name, so the source's `latents_dir` serves both sides.

    python scripts/split_index_by_match.py <source dir> <out root> 0.1 0.2 ... 0.9
"""

import hashlib
import json
import sys
from pathlib import Path


def match_u(match_id: str) -> float:
    """A uniform [0, 1) draw fixed by the match id, the same for every x."""
    return int(hashlib.sha1(match_id.encode()).hexdigest(), 16) / 16**40


def main(src: str, out: str, *xs: str) -> None:
    src_dir, out_dir = Path(src), Path(out)
    index = json.loads((src_dir / "index.json").read_text())
    entries = index["entries"]
    shards = sorted(p.name for p in src_dir.glob("*.tar"))
    for x in map(float, xs):
        for side, keep in (("lo", lambda u: u < x), ("hi", lambda u: u >= x)):
            d = out_dir / f"x{x:g}" / side
            d.mkdir(parents=True, exist_ok=True)
            kept = [e for e in entries if keep(match_u(e["gi_metadata"]["match_id"]))]
            for name in shards:
                link = d / name
                if not link.exists():
                    link.symlink_to(src_dir / name)
            (d / "index.json").write_text(
                json.dumps({**index, "total_samples": len(kept), "entries": kept})
            )
            hours = sum(e["duration"] for e in kept) / 3600
            print(f"x={x:g} {side}: {len(kept)} recordings, {hours:.0f} h")


if __name__ == "__main__":
    main(*sys.argv[1:])
