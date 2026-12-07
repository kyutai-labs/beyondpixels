"""The Profile: the world's physics, as fitted constants and empirical distributions.

Every quantity carries its provenance (`Origin`): `fitted` from the corpus statistics, or `prior`
when it is a Rocket League constant the data is consistent with but cannot settle (see `fit.py`).
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Hist:
    """An empirical distribution as bin edges + normalised probabilities."""

    edges: list[float]
    probs: list[float]
    n: int = 0

    def __post_init__(self):
        if len(self.edges) != len(self.probs) + 1:
            raise ValueError(
                f"histogram needs len(edges) == len(probs)+1, "
                f"got {len(self.edges)} and {len(self.probs)}"
            )
        total = sum(self.probs)
        if total > 0:
            self.probs = [p / total for p in self.probs]

    def sample(self, rng) -> float:
        """Inverse-CDF sample, uniform inside the chosen bin."""
        if not self.probs:
            return 0.0
        cum, acc = [], 0.0
        for p in self.probs:
            acc += p
            cum.append(acc)
        i = bisect.bisect_left(cum, rng.random())
        i = min(i, len(self.probs) - 1)
        return rng.uniform(self.edges[i], self.edges[i + 1])

    def mean(self) -> float:
        return sum(p * (self.edges[i] + self.edges[i + 1]) / 2 for i, p in enumerate(self.probs))

    def to_json(self) -> dict:
        return {"kind": "hist", "edges": self.edges, "probs": self.probs, "n": self.n}


@dataclass(frozen=True)
class Origin:
    """Where one value came from: `fitted` or `prior`, and the detail (`n=...` or a reason)."""

    source: str
    detail: str = ""


@dataclass
class Profile:
    """Constants + distributions + where each one came from."""

    constants: dict[str, float] = field(default_factory=dict)
    distributions: dict[str, Hist] = field(default_factory=dict)
    origins: dict[str, Origin] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def const(self, name: str, default: float | None = None) -> float:
        if name in self.constants:
            return self.constants[name]
        if default is None:
            raise KeyError(
                f"no constant {name!r} in profile (have: {', '.join(sorted(self.constants))})"
            )
        return default

    def dist(self, name: str) -> Hist:
        if name not in self.distributions:
            raise KeyError(
                f"no distribution {name!r} in profile (have: "
                f"{', '.join(sorted(self.distributions))})"
            )
        return self.distributions[name]

    def sample(self, name: str, rng) -> float:
        return self.dist(name).sample(rng)

    def to_json(self) -> dict:
        return {
            "meta": self.meta,
            "constants": self.constants,
            "origins": {
                k: {"source": o.source, "detail": o.detail} for k, o in self.origins.items()
            },
            "distributions": {k: v.to_json() for k, v in self.distributions.items()},
        }

    @staticmethod
    def from_json(d: dict) -> Profile:
        return Profile(
            constants=dict(d["constants"]),
            distributions={
                k: Hist(list(v["edges"]), list(v["probs"]), int(v.get("n", 0)))
                for k, v in d["distributions"].items()
            },
            origins={k: Origin(v["source"], v.get("detail", "")) for k, v in d["origins"].items()},
            meta=dict(d.get("meta", {})),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2, sort_keys=True)
            f.write("\n")

    @staticmethod
    def load(path: str) -> Profile:
        with open(path, encoding="utf-8") as f:
            return Profile.from_json(json.load(f))
