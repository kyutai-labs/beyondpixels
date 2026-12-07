"""Every paper sweep builds, and every arm of a training sweep composes a valid hydra config.

A sweep that names a config key the code no longer has fails here, on a laptop, instead of
three days into a cluster job.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

pytest.importorskip("launcheon")

from hydra import compose, initialize_config_dir

SWEEPS = Path(__file__).resolve().parents[1]
CONFIG_DIR = SWEEPS.parents[1] / "packages" / "training" / "config"
FILES = sorted(
    p
    for d in (SWEEPS, SWEEPS.parent / "vizdoom")
    for p in d.glob("*.py")
    if not p.name.startswith("_")
)
sys.path.insert(0, str(SWEEPS))
from _paper import load_sweep  # noqa: E402 (after the sys.path insert)


@pytest.mark.parametrize("path", FILES, ids=[f"{p.parent.name}/{p.stem}" for p in FILES])
def test_sweep_composes(path: Path) -> None:
    sys.path.insert(0, str(path.parent))
    module = load_sweep(path)
    # A sweep with one grid per sub-command (`sweep.py <which> {cmd,submit}`) lists them as
    # EXPERIMENT_GRIDS, name -> builder. A builder that scores runs not on this disk raises
    # LookupError and is skipped.
    builders = getattr(module, "EXPERIMENT_GRIDS", {"": lambda: module.EXPERIMENT_GRID})
    experiments = []
    for build in builders.values():
        try:
            experiments += list(build())
        except LookupError:
            continue
    if not experiments and hasattr(module, "EXPERIMENT_GRIDS"):
        pytest.skip(f"{path.name}: none of its runs to score is on this disk")
    assert experiments, f"{path.name} expands to no experiment"
    for exp in experiments:
        tokens = shlex.split(exp.get_cmd())
        script = next(t for t in tokens if t.endswith((".py", ".sh")) and "/" in t)
        assert (SWEEPS.parents[1] / script).exists(), script
        config = CONFIG_DIR / f"{Path(script).stem}.yaml"
        if not config.exists():  # an argparse script, not a hydra trainer
            continue
        overrides = [t for t in tokens[tokens.index(script) + 1 :] if "=" in t]
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            compose(config_name=config.stem, overrides=overrides)
