# RoLeSynth design notes

Findings about the Rocket Science data and the engine that the code cites by number
(`OBSERVATIONS.md #N`). Each note states what was observed and what the engine does about it.

## 1. Demolitions are absent from random 4 s clips

0 `is_demolished` onsets in 624k sampled car-frames: a demolition is rare and bursty, so a random
4 s window almost never contains one. The clips cannot calibrate the rate. Demolitions are modelled
from the game mechanic instead (genuine supersonic speed and front-on contact,
`match.py:_car_car_demolitions`). Whole recorded matches give the rate the engine targets (~1 per
5 min).

## 2. `attacker_player_id` is sticky

It is set on ~1% of car-frames while `is_demolished` is almost never true: the field means "who
last demolished me" and is never reset to -1. The engine keeps it sticky.

## 3. Collisions contaminate the free-fall gravity estimate

Ball frame pairs with z > 300 give a mode at -660 uu/s² plus ~18% of samples near +20 (mid-air
touches). Constants fit from "physically clean" filters use robust statistics (median or mode),
not the mean. See also #9.

## 4. A goal freeze outlasts a 4 s clip

After a goal the ball freezes bit for bit to the end of the clip. A full goal, celebration and
kickoff cycle never fits in one clip, so the kickoff structure (celebration ~3 s, countdown, spawn
spots) comes from game knowledge, not from fitting the clips.

## 5. Rare-per-frame statistics converge slowly

`bounce_restitution` and `car_speed_SS` have the largest histogram distances at every round of
the corpus statistics, because their effective sample per file is small. They converge by ~2,000
files. This is expected variance, not an estimator bug.

## 6. The baseline policy did not manage boost

Over match-length runs, `normal` cars drained boost and never refilled. Cars now detour to the
nearest pad worth taking (all 34 pads, `_nearest_pad`).

## 7. Mechanics the data cannot check need game knowledge

With no demolitions to compare against, only game knowledge flagged a first demolition trigger
that produced 71 demolitions in one 5-minute match. Three causes: a loose "faster than" trigger
instead of supersonic, an attacker that stopped boosting just before impact, and supersonic cars
tunnelling through each other between ticks. Rule: the data calibrates common physical quantities.
Rare events and match-scale structure come from game mechanics, with the data as a sanity check.

## 8. Sustained aerials

Aerials hold boost while airborne toward a predicted intercept (`_try_aerial`), with real pitch.
Their frequency is a knob set from game knowledge, not a measured rate.

## 9. Ball air drag

Forward-simulating clean recorded ball flights showed a pure ballistic model drifting 62 uu in
1.55 s, with vx and vy decaying in the same proportion: a global air drag. The fit gives
`ball_drag_per_s = -0.0309` (consistent within ±0.0005 across 10 windows). Refitting gravity jointly
with drag gives -649.4 (Rocket League: -650). Both are refit by `rlsynth fit`
(`world_profile/freeflight.py`). The 1 s position error drops from 34.9 to 20.9 uu.

## 10. Kickoffs end at the first touch

The kickoff used to end on a fixed timer, so a car could sit against a frozen ball for up to 3 s.
The kickoff now ends the tick a car reaches the ball, and that tick is replayed under live rules,
so the ending touch moves the ball. `schema/spec.py` checks for this class of bug: interactions
that must happen, not only values that must be in range.

## 11. Validating whole games, not only ball physics

Distribution checks (histograms against the corpus) did not catch #10: a frozen ball at each
kickoff barely changes full-match histograms. Validation therefore has two layers: distributions,
and interaction checks (no ball motionless next to a car for long, kickoff durations that vary,
goals in long matches). Each check is tested by re-injecting the bug it targets.

## 12. Ball-car collisions

A touch used to overwrite the ball velocity with a fixed upward kick, which juggled the ball above
groups of cars. Touches are now a reflection impulse off the contact normal. Three related fixes:
`on_ground` is derived from position every tick (cars could levitate), a ball resting on a roof
slides off (sphere-on-sphere contact is unstable), and teammates rotate (only the closest one
challenges) instead of all four cars converging under the ball.

## 13. The arena is an octagon

Cars were clamped to the field rectangle, so 3.5% of car-frames in a 5-minute match sat outside
the corner chamfer `|x| + |y| <= 8064`. The real data never does this. The chamfer is recorded in
the world profile (`field_corner_sum_uu`), but the car clamp in `sim/world.py` is still per axis,
so corner excursions remain a known gap.

## 14. Boost pad layout

Two of the six big pads were behind the goals instead of at midfield on the side walls
(`(±3584, 0)`), which pulled boost-hungry cars toward their own goal line. `schema/arena.py` holds
the canonical 34-pad layout.

## 15. Only the ball freezes after a goal

In the corpus, the ball stays frozen after a goal (0.00 uu/tick) while the cars keep driving
(16-106 uu/tick). The engine used to freeze everything, so cars stood still and stateful abilities
kept their flags through the pause. The `GOAL_PAUSE` phase now freezes the ball and the clock only.

## 16. `jump_time > 0` with `has_jumped == false`

The declarative schema's flag-causality invariant found this in 1.4% of generated car-frames (0 in
the corpus): timers were not cleared with their flags at respawn. They are now cleared together,
and the invariant stays in `schema/spec.py`.
