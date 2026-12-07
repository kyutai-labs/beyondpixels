"""Persistent player slots for ViZDoom deathmatch state streams.

A game has a fixed set of players (ego + bots). ViZDoom's object id of a player vanishes when it dies (the
corpse is a different, non-player object) and a fresh id appears when it respawns, so raw ids are not
identities. SlotTracker maps every player object to a persistent slot, causally (frame by frame):

  * continuing ids keep their slot; the ego ("Self" category) is always slot 0;
  * a vanished id marks its slot dead (alive=False) and remembers death tic/position;
  * new ids are matched to dead slots (or to free slots while bots are still joining) with the Hungarian
    algorithm on a cost made of
      - timing: -log p(respawn delay), delay = tic - death_tic, with p from ZDoom's bot respawn rule
        (bots press "use" ~1-1.5 s after dying), so infeasible if too early, FIFO-ish otherwise;
      - spawn points: when DM start positions are known (learnt online from observed spawns), a new id that
        does not appear at a spawn point cannot be a respawn (e.g. it is a join or a glitch) -> penalty;
  * cross-check with the per-player frag counters (PLAYERn_FRAGCOUNT): slot k <-> player number is fixed at
    join time (players are numbered in join order, ego first). A suicide (a counter goes DOWN while exactly
    one id vanishes) names the dead slot's player number; if it disagrees with the slot we hold, the two slots'
    current states are swapped (the error is repaired from then on) and `fixups` is incremented.

Output per frame: list of dicts {slot, obj_id, alive, just_respawned, x, y, z, angle, player_number}.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e6


class Slot:
    __slots__ = (
        "alive",
        "angle",
        "death_pos",
        "death_tic",
        "ever_seen",
        "k",
        "obj_id",
        "player_number",
        "pos",
        "spawn_tic",
    )

    def __init__(self, k, player_number=None):
        self.k = k
        self.obj_id = None
        self.alive = False
        self.pos = None
        self.angle = None
        self.death_tic = None
        self.death_pos = None
        self.spawn_tic = None
        self.player_number = player_number
        self.ever_seen = False


class SlotTracker:
    def __init__(self, n_players=None, respawn_delay=36, tol=3, spawn_radius=48.0):
        """n_players: ego + bots if known (recommended). respawn_delay: engine bots respawn exactly this many
        tics after dying (measured: 36 tics for >99% of ground-truth respawns); tol covers frameskip quantisation."""
        self.n = n_players
        self.respawn_delay, self.tol, self.spawn_radius = respawn_delay, tol, spawn_radius
        self.slots = [Slot(0, player_number=0)]  # ego
        self.by_id = {}
        self.spawn_points = []  # learnt DM start positions
        self.prev_frags = None
        self.fixups = 0
        self.n_ambiguous = 0  # respawn decisions with >1 plausible dead slot
        self.next_pnum = 1

    # --- costs -----------------------------------------------------------------------------------------
    def _delay_cost(self, delay):
        d = delay - self.respawn_delay
        if abs(d) <= self.tol:
            return 0.05 * abs(d)  # exact delay preferred: separates deaths one step apart
        if d < 0:
            return 3.0 + 0.01 * (-d)  # too early: very unlikely
        return (
            1.2 + 0.0005 * d
        )  # late (forced respawn): allowed, but a join is likelier while slots are free

    def _at_spawn(self, p):
        return any(
            (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < self.spawn_radius**2
            for q in self.spawn_points
        )

    def _learn_spawn(self, p):
        if not self._at_spawn(p):
            self.spawn_points.append((p[0], p[1]))

    # --- main ------------------------------------------------------------------------------------------
    def update(self, tic, players, frags=None):
        """players: iterable of (id, category, x, y, z, angle); frags: per-player-number frag counters or None."""
        cur = {p[0]: p for p in players}
        just = set()
        # 1) vanished ids -> deaths
        vanished = []
        for oid in list(self.by_id):
            if oid not in cur:
                s = self.slots[self.by_id.pop(oid)]
                s.alive = False
                s.obj_id = None
                s.death_tic = tic
                s.death_pos = s.pos
                vanished.append(s.k)
        # 2) continuing ids
        new = []
        for oid, p in cur.items():
            if oid in self.by_id:
                s = self.slots[self.by_id[oid]]
                s.pos = (p[2], p[3], p[4])
                s.angle = p[5]
            elif p[1] == "Self":
                s = self.slots[0]
                self._attach(s, oid, p, tic)
                just.add(0)
            else:
                new.append(p)
        # 3) new ids -> Hungarian over dead slots + free (not yet joined) slots
        if new:
            new.sort(key=lambda p: p[0])
            # same-step respawns: ids were found to DEcrease with player number (6 of 7 ground-truth cases)
            dead = sorted(
                (s for s in self.slots[1:] if not s.alive), key=lambda s: -s.player_number
            )
            n_free = (self.n - len(self.slots)) if self.n else len(new)
            cols = [("dead", s) for s in dead] + [("free", None)] * max(0, n_free)
            if cols:
                C = np.full((len(new), len(cols)), BIG)
                for i, p in enumerate(new):
                    spawn_pen = (
                        0.0 if (not self.spawn_points or self._at_spawn((p[2], p[3]))) else 1.0
                    )
                    for j, (kind, s) in enumerate(cols):
                        if kind == "dead" and s.death_tic is not None:
                            # tiny tie-breaker: i-th new id <-> i-th dead slot by player number
                            C[i, j] = (
                                self._delay_cost(tic - s.death_tic) + spawn_pen + 1e-4 * abs(i - j)
                            )
                        elif kind == "dead":  # created but never seen
                            C[i, j] = 0.2
                        else:
                            C[i, j] = (
                                1.0  # join: preferred over a late respawn, not over an on-time one
                            )
                plausible = (C[:, : len(dead)] < 0.2).sum(1)
                self.n_ambiguous += int((plausible > 1).sum())
                r, c = linear_sum_assignment(C)
                for i, j in zip(r, c):
                    kind, s = cols[j]
                    if C[i, j] >= BIG:
                        continue
                    if kind == "free":
                        s = Slot(len(self.slots), player_number=self.next_pnum)
                        self.next_pnum += 1
                        self.slots.append(s)
                    elif s.ever_seen:
                        self._learn_spawn((new[i][2], new[i][3]))
                    self._attach(s, new[i][0], new[i], tic)
                    just.add(s.k)
            # any unassigned new id (more ids than slots): open an overflow slot rather than drop it
            for p in new:
                if p[0] not in self.by_id:
                    s = Slot(len(self.slots), player_number=self.next_pnum)
                    self.next_pnum += 1
                    self.slots.append(s)
                    self._attach(s, p[0], p, tic)
                    just.add(s.k)
        # 4) frag-counter cross-check on suicides
        if frags is not None:
            if self.prev_frags is not None and len(vanished) == 1:
                down = [i for i, (a, b) in enumerate(zip(self.prev_frags, frags)) if b < a]
                if len(down) == 1:
                    self._enforce(vanished[0], down[0])
            self.prev_frags = list(frags)
        return [
            dict(
                slot=s.k,
                obj_id=s.obj_id,
                alive=s.alive,
                just_respawned=s.k in just,
                x=s.pos[0] if s.pos else None,
                y=s.pos[1] if s.pos else None,
                z=s.pos[2] if s.pos else None,
                angle=s.angle,
                player_number=s.player_number,
            )
            for s in self.slots
        ]

    def _attach(self, s, oid, p, tic):
        s.obj_id = oid
        s.alive = True
        s.pos = (p[2], p[3], p[4])
        s.angle = p[5]
        s.spawn_tic = tic
        s.ever_seen = True
        self.by_id[oid] = s.k

    def _enforce(self, k, pnum):
        """Slot k just died and its death was a suicide of player number pnum: the slot holding pnum is k."""
        if self.slots[k].player_number == pnum:
            return
        other = next((s for s in self.slots if s.player_number == pnum), None)
        if other is None or other.k == 0 or k == 0:
            return
        # swap the dynamic state so that player-number labels stay fixed to slots
        a, b = self.slots[k], other
        for f in ("obj_id", "alive", "pos", "angle", "death_tic", "death_pos", "spawn_tic"):
            va, vb = getattr(a, f), getattr(b, f)
            setattr(a, f, vb)
            setattr(b, f, va)
        for s in (a, b):
            if s.obj_id is not None:
                self.by_id[s.obj_id] = s.k
        self.fixups += 1
