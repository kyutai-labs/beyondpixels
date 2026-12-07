"""Named world profiles: the fitted physics, plus which abilities exist in that world.

| name                  | abilities |
|-----------------------|-----------|
| `ground_truth`        | --        |
| `ground_truth_magnet` | `magnet`  |
| `ground_truth_hover`  | `hover`   |

"Does this world have magnets?" is a property of the world; "how strong is the magnet?" is a
behaviour knob in the game profile's `param_spec`. Keeping availability and strength apart lets
one world be shared by many player profiles.
"""

from __future__ import annotations

from .model import Profile

#: name -> the abilities that exist in that world. Every variant runs the fitted physics.
VARIANTS: dict[str, tuple[str, ...]] = {
    "ground_truth": (),
    "ground_truth_magnet": ("magnet",),
    "ground_truth_hover": ("hover",),
}


class WorldProfile:
    """A named physics profile plus the abilities that exist in that world."""

    __slots__ = ("abilities", "name", "profile")

    def __init__(self, name: str, profile: Profile, abilities: tuple[str, ...]):
        self.name = name
        self.profile = profile
        self.abilities = abilities

    def require_ability(self, ability: str) -> None:
        """Fail loudly when a roster asks for an ability this world does not have, rather than
        producing magnet-flavoured trajectories labelled as ground-truth physics."""
        if ability not in self.abilities:
            raise ValueError(
                f"world profile {self.name!r} does not have the {ability!r} ability; pick a world "
                f"that enables it ({', '.join(n for n, a in VARIANTS.items() if ability in a)})"
            )


def load(name: str = "ground_truth", base_path: str | None = None) -> WorldProfile:
    """Load a named world profile. `base_path` is the fitted profile every variant starts from
    (default: the shipped `rlsynth.assets.PROFILE`)."""
    if base_path is None:
        from ..assets import PROFILE as base_path
    if name not in VARIANTS:
        raise ValueError(f"unknown world profile {name!r}; known: {', '.join(sorted(VARIANTS))}")
    return WorldProfile(name, Profile.load(base_path), VARIANTS[name])
