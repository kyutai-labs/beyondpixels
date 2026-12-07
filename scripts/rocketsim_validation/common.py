"""Shared set-up for the RocketSim validation (Appendix G.2): the flat arena, and one json writer.

RocketSim is an optional dependency, never vendored. Install it into the repo env with

    uv sync --all-packages --frozen --no-install-package launcheon --extra rocketsim

which pulls `rocketsim==2.2.1` (PyPI, mtheall's MIT Python bindings of ZealanL's RocketSim, a
prebuilt abi3 wheel) as an extra of the `rlsynth` package. Nothing has to be compiled.

THE FLAT ARENA. RocketSim's build tells you to dump the soccar collision meshes from an installed
copy of the game. Those are game-derived assets; we do not obtain them. `Arena` builds the floor,
the ceiling and the two side walls as analytic planes and only takes the corner ramps, back walls
and goal mouths from the meshes, and the one thing in the way is a non-empty check on the mesh
list (the mesh-hash check is a warning). So `init_flat_arena` writes a single degenerate triangle
parked 50,000 uu below the floor (56 bytes, no game data) and points RocketSim at it. That is the
domain rlsynth models too: an axis-aligned box with no corner or goal geometry.

This is the pre-release `scripts/rocketsim_validation/make_stub_mesh.py`
(the original validation code), with the output directory a parameter.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

_INITIALISED: str | None = None


def write_stub_mesh(root: Path) -> Path:
    """Write the stub `.cmf` under `root/soccar/` and return `root`.

    Format (RocketSim src/CollisionMeshFile/CollisionMeshFile.cpp), little-endian:
        int32 numTris, int32 numVertices, numTris*(3*int32), numVertices*(3*float32)
    Vertices are in Bullet units (1 BT = 50 uu).
    """
    out = Path(root) / "soccar" / "stub.cmf"
    out.parent.mkdir(parents=True, exist_ok=True)
    verts = [(0.0, 0.0, -1000.0), (1.0, 0.0, -1000.0), (0.0, 1.0, -1000.0)]  # -50000 uu
    blob = struct.pack("<ii", 1, 3) + struct.pack("<iii", 0, 1, 2)
    for v in verts:
        blob += struct.pack("<fff", *v)
    out.write_bytes(blob)
    return Path(root)


def init_flat_arena(out_dir: Path):
    """Import RocketSim and initialise it on the stub mesh; returns the `RocketSim` module.

    `rs.init` may be called once per process, so later calls reuse the first initialisation.
    """
    global _INITIALISED
    try:
        import RocketSim as rs
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise SystemExit(
            "RocketSim is not installed. It is an optional extra of rlsynth:\n"
            "  uv sync --all-packages --frozen --no-install-package launcheon --extra rocketsim"
        ) from e
    if _INITIALISED is None:
        meshes = write_stub_mesh(Path(out_dir) / "stub_meshes")
        rs.init(str(meshes))
        _INITIALISED = str(meshes)
    return rs


def write_json(out_dir: Path, name: str, payload: Any) -> Path:
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, default=str))
    return path


def rlsynth_profile():
    """The shipped fitted world profile (rlsynth.assets.PROFILE), the one the paper's data used.

    It is byte-identical to the pre-release world profile the validation ran on.
    """
    from rlsynth.assets import PROFILE
    from rlsynth.world_profile.model import Profile

    return Profile.load(PROFILE)
