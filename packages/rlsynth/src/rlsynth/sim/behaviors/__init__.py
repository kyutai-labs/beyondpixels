"""Behaviours: how a car decides what to do.

A behaviour is any callable ``(car, world, dt) -> None``, called once per car per tick right
before ``car.physics_step`` (which integrates position, applies gravity when airborne, clamps to
the arena and updates the ground/supersonic/jump bookkeeping). It either sets an intent and lets
``_apply_drive`` in ``builtin.py`` turn it into held keys and motion, or overrides state directly
(``magnet.py`` writes ``world.ball.vel``).

On ``world``: ``ball``, ``cars`` (never assume four), ``profile`` (the fitted ``Profile``: draw
from its distributions rather than inventing numbers), ``rng`` (the run's only randomness source:
use it, not ``random``), and the clocks (``phase``, ``phase_timer``, ``score``,
``time_remaining``, ``is_overtime``, ``tick``).

On ``car``: every schema field, plus ``temperament`` (``aggression``, ``boost_greed``,
``discipline``), ``p`` (this tick's behaviour knobs), ``extra`` (serialised into the output frame:
the whole new-ability mechanism), ``state`` (private scratch, not serialised) and ``attacker``
(sticky: the last demolisher, never reset; OBSERVATIONS.md #2).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

#: A behaviour is a plain callable ``(car, world, dt) -> None``.
Behavior = Callable[[Any, Any, float], None]

#: name -> behaviour, populated by ``@register`` at import time. A player profile's
#: ``base_behavior`` names one of these.
REGISTRY: dict[str, Behavior] = {}


def register(name: str):
    """Decorator: publish a behaviour under `name`."""

    def deco(fn: Behavior) -> Behavior:
        if name in REGISTRY and REGISTRY[name] is not fn:
            raise ValueError(f"behaviour name {name!r} is already registered")
        REGISTRY[name] = fn
        return fn

    return deco


def resolve(player: str):
    """A player profile name -> the ``SlotSpec`` ``make_match`` builds that car from."""
    from ...game_profile.model import SlotSpec, default_book

    book = default_book()
    base = book.base_behavior_of(player)
    if base not in REGISTRY:
        raise ValueError(
            f"player profile {player!r} names unknown base behaviour {base!r}; "
            f"known: {', '.join(sorted(REGISTRY))}"
        )
    temperament = dict(book.resolved_temperament(player)) or None
    return SlotSpec(REGISTRY[base], temperament, book=book, profile_name=player)


# Importing these populates REGISTRY. Kept at the bottom so `register` already exists.
from . import builtin, hover, magnet, replay_keys  # noqa: E402, F401
