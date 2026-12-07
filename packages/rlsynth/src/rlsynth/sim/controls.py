"""The held-control layer: an intent becomes a key the car COMMITS to, for a corpus-like dwell.

WHY THIS FILE EXISTS.

Before this, keys were an OBSERVATION of realized motion (`sim/actions.py`): the drive re-solved
for the exact target heading 20 times a second, re-drew the requested speed from a histogram every
tick, and `record` read the resulting velocity change back out as a key. Every key the model was
trained on therefore lasted about as long as one controller decision, which is one tick. The
consequence was measured with the action probe, over 1 s ground windows, as the share of windows
in which a key is held for the WHOLE second:

    key          corpus   normal_only   zoo_only   zoo2
    nothing       56.9%       92.8%       83.8%     82.7%
    W             37.5%        0.5%        1.5%      1.0%
    W + boost      3.9%        0.1%        0.0%      0.0%

A real driver holds throttle for a second at a time in 37% of windows. A zoo2 car did it in 1%.
`zoo2` fixed the RATE statistics -- turn_flip_hz 2.33 -> 1.02 against the
corpus's 0.95 -- with a Schmitt trigger and a speed deadband, but a deadband only removes the
smallest corrections. It cannot make a key LAST, because the decision is still remade every tick.

So the direction is inverted here. The controller commits to a key, the key drives the physics,
and the key is recorded because it is what was pressed. Causality is preserved by construction --
the property `sim/actions.py` was written to protect -- and the hold duration becomes a first-class
quantity that can be fitted to the corpus instead of falling out of a control loop.

THE MODEL: ONE ALTERNATING RENEWAL PROCESS PER CHANNEL.

Three channels -- `throttle` (W or S), `steer` (A or D), `boost` -- each in one of two states, and
each holding that state for a dwell drawn from a measured distribution. On expiry:

  * held -> released, for a dwell from that channel's OFF histogram. ALWAYS. Without the forced
    release a channel whose intent never changes would renew straight back into the same key and
    the two runs would merge into one unbounded hold.
  * released -> held, taking the key from the intent AT THAT MOMENT, for a dwell from the ON
    histogram. If the intent wants nothing, another OFF dwell is drawn and the intent is asked
    again when it expires.

The intent therefore chooses WHICH key and WHETHER to start; the histograms choose HOW LONG. When
the intent always wants throttle the press rate comes out at mean_on / (mean_on + mean_off) =
16.6 / (16.6 + 8.4) = 66.4%, against the corpus's 66.5%, with no further tuning -- that identity is
the reason both histograms are fitted and not just the ON one.

The cost is honest and worth stating: a car holds a key for up to ten seconds whether or not it
still wants to. That IS the corpus's behaviour, and it is why a corpus car overshoots the ball.

THE HISTOGRAMS ARE MEASURED, NOT CHOSEN. `role_multi_260605_576p_20fps_physics_test`, 8 shards,
36 action streams, 352,000 frames at 20 fps, 2026-09-22. Re-derive with the same run-length count
over the `keys` list of any corpus `.jsonl`. Buckets are the reported ones; the top bucket's upper
edge is set so the bucket-midpoint mean reproduces the measured mean run length, which is the only
free number here and moves nothing else.

    channel   corpus key   press%   mean ON (frames)   mean OFF (frames)
    throttle  W            66.5      16.6                8.4
    brake     S             7.5       3.7               45.3
    steer     A / D        21.2       4.4               16.5     (the pair, pooled)
    boost     LShiftKey    31.9      10.0               21.3
    jump      Space        10.1       3.8               33.7

Jump is not a channel: it is a trigger the physics fires, and only its HOLD is drawn here. The old
geometric hold (`JUMP_HOLD_CONTINUE_P` 0.9, mean 10 frames) was twice the corpus's 3.8 and had
none of its shape -- 8% of synthetic runs were a single frame against the corpus's 36%.
"""

from __future__ import annotations

#: The frame rate the histograms were measured at. Dwells are converted to SECONDS on draw, so a
#: profile that generates at another fps holds a key for the same real time, not the same tick
#: count.
HIST_FPS = 20.0

#: `channel -> (lo_frames, hi_frames, weight_pct)`. A draw picks a bucket by weight and then a
#: length uniformly inside it. Weights are the measured percentages and need not sum to exactly
#: 100; the draw normalises.
ON_HIST: dict[str, tuple[tuple[int, int, float], ...]] = {
    "throttle": (
        (1, 1, 23.0),
        (2, 2, 17.0),
        (3, 4, 16.9),
        (5, 8, 13.4),
        (9, 14, 6.6),
        (15, 20, 4.0),
        (21, 40, 8.5),
        (41, 80, 5.7),
        (81, 205, 5.0),
    ),
    "brake": (
        (1, 1, 36.8),
        (2, 2, 25.1),
        (3, 4, 23.5),
        (5, 8, 12.8),
        (9, 14, 1.2),
        (15, 20, 0.1),
        (21, 40, 0.0),
        (41, 80, 0.0),
        (81, 327, 0.5),
    ),
    "steer": (
        (1, 1, 35.2),
        (2, 2, 25.0),
        (3, 4, 20.1),
        (5, 8, 10.5),
        (9, 14, 4.6),
        (15, 20, 2.1),
        (21, 40, 1.8),
        (41, 80, 0.1),
        (81, 235, 0.45),
    ),
    "boost": (
        (1, 1, 22.4),
        (2, 2, 17.4),
        (3, 4, 20.4),
        (5, 8, 16.7),
        (9, 14, 10.7),
        (15, 20, 5.1),
        (21, 40, 4.2),
        (41, 80, 0.5),
        (81, 223, 2.6),
    ),
    "jump": (
        (1, 1, 36.1),
        (2, 2, 25.0),
        (3, 4, 20.1),
        (5, 8, 13.2),
        (9, 14, 4.1),
        (15, 20, 0.7),
        (21, 40, 0.4),
        (41, 80, 0.1),
        (81, 219, 0.4),
    ),
}

OFF_HIST: dict[str, tuple[tuple[int, int, float], ...]] = {
    "throttle": (
        (1, 1, 20.1),
        (2, 2, 15.1),
        (3, 4, 18.7),
        (5, 8, 22.1),
        (9, 14, 14.0),
        (15, 20, 5.2),
        (21, 40, 3.3),
        (41, 80, 0.3),
        (81, 205, 1.0),
    ),
    "brake": (
        (1, 1, 12.5),
        (2, 2, 8.3),
        (3, 4, 11.6),
        (5, 8, 11.9),
        (9, 14, 10.7),
        (15, 20, 7.2),
        (21, 40, 11.9),
        (41, 80, 11.4),
        (81, 349, 14.4),
    ),
    "steer": (
        (1, 1, 15.2),
        (2, 2, 12.3),
        (3, 4, 18.3),
        (5, 8, 17.0),
        (9, 14, 12.7),
        (15, 20, 7.5),
        (21, 40, 9.9),
        (41, 80, 4.3),
        (81, 307, 3.1),
    ),
    "boost": (
        (1, 1, 19.3),
        (2, 2, 15.4),
        (3, 4, 16.3),
        (5, 8, 12.8),
        (9, 14, 9.1),
        (15, 20, 5.2),
        (21, 40, 9.0),
        (41, 80, 6.1),
        (81, 245, 6.8),
    ),
}

_TOTALS = {
    name: {k: sum(w for _, _, w in h) for k, h in table.items()}
    for name, table in (("on", ON_HIST), ("off", OFF_HIST))
}


def draw_dwell_s(channel: str, on: bool, rng, scale: float = 1.0) -> float:
    """One hold (or gap) length for this channel, in SECONDS.

    `scale` multiplies the drawn length, so a profile can make one player hold keys longer than
    another WITHOUT changing the shape of the distribution -- the thing that was measured.
    """
    table = ON_HIST if on else OFF_HIST
    hist = table[channel]
    total = _TOTALS["on" if on else "off"][channel]
    u = rng.random() * total
    for lo, hi, w in hist:
        u -= w
        if u <= 0.0:
            frames = lo if hi <= lo else lo + int(rng.random() * (hi - lo + 1))
            return max(1, frames) * scale / HIST_FPS
    return hist[-1][0] * scale / HIST_FPS


def held(
    car,
    world,
    name: str,
    want,
    dt: float,
    scale: float = 1.0,
    on_hist: str | None = None,
    off_hist: str | None = None,
    urgent: bool = False,
    release: bool = False,
):
    """This tick's value for one channel: the committed one, not the wanted one.

    `want` is what the intent asks for right now -- a key name, or None for "nothing". The return
    is what the car is actually pressing: the value it committed to, held until its dwell runs out.

    `on_hist` names the histogram a NEW hold is drawn from, which is not always `name`: throttle
    and brake are one physical axis with two different corpus distributions (mean hold 16.6 frames
    against 3.7), so the caller passes "brake" when the intent is S. `off_hist` is the gap
    histogram and defaults to `name`.

    State lives in `car.state` as two plain entries per channel, so it survives `Car` snapshots and
    the reaction-delay view like every other piece of car state.
    """
    val_key, left_key = f"ctl_{name}", f"ctl_{name}_left"
    left = car.state.get(left_key, 0.0) - dt
    if release and car.state.get(val_key) is not None:
        # Cut a HOLD short, the mirror of `urgent`. The steering key uses it when the car comes
        # on line: a drawn dwell that outlives the corner would keep the key down while nothing
        # turns, and the corpus's long steering holds are long CORNERS, not long straights. The
        # realized hold distribution is then min(drawn, corner), which is shorter than the corpus's
        # -- `key_hold_scale` is the knob that puts the mean back.
        left = 0.0
    if urgent and car.state.get(val_key) is None:
        # Cut a GAP short, never a hold. A driver facing the wrong way does not wait out a pause
        # before turning, but they do finish the turn they started. Only the OFF dwell is skipped,
        # so the measured hold-length distribution is untouched and only the press RATE moves.
        left = 0.0
    if left > 0.0:
        car.state[left_key] = left
        return car.state.get(val_key)
    was_on = car.state.get(val_key) is not None
    if was_on or want is None:
        # A held key is ALWAYS released at the end of its dwell. See the module docstring: renewing
        # straight back into the same key merges two runs and destroys the distribution.
        car.state[val_key] = None
        car.state[left_key] = draw_dwell_s(off_hist or name, False, world.rng, scale)
        return None
    car.state[val_key] = want
    car.state[left_key] = draw_dwell_s(on_hist or name, True, world.rng, scale)
    return want


def jump_hold(car, rng, fired: bool, dt: float) -> bool:
    """Is the jump key down this tick? Drawn from the corpus's `Space` hold distribution.

    A press starts on the tick the physics fires a jump or a dodge, and lasts a drawn number of
    frames. Holding jump after the impulse does nothing in the real game either, so the extra
    frames are honest.
    """
    left = car.state.get("jump_key_left", 0.0)
    if fired:
        left = max(left, draw_dwell_s("jump", True, rng))
    if left <= 0.0:
        car.state["jump_key_left"] = 0.0
        return False
    car.state["jump_key_left"] = left - dt
    return True
