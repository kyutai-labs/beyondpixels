import torch
from test_model import make_batch, tiny_config

from data.physical_states import PhysicalStateSpec
from physical_world_model.augment import MatchAugment
from physical_world_model.model import PhysicalWorldModel

KEYS = ["W", "A", "S", "D", "Q", "E", "Space", "LShiftKey", "LControlKey"] + [
    f"K{i}" for i in range(10)
]
LOADED = PhysicalStateSpec(("cars.is_local",))
COL = {name: i for i, name in enumerate(LOADED.field_names)}


def augment() -> MatchAugment:
    return MatchAugment(["cars.is_local"], KEYS)


def draws(b: int, perm=None, teams=None, flip_x=False, flip_y=False):
    """Deterministic draws: identity permutation and the batch's own colours unless given."""
    perm = torch.arange(4).expand(b, 4) if perm is None else torch.as_tensor(perm).expand(b, 4)
    return (
        perm,
        teams,
        torch.full((b,), flip_x, dtype=torch.bool),
        torch.full((b,), flip_y, dtype=torch.bool),
    )


def apply(aug, batch, **kwargs):
    batch = batch.clone()
    perm, teams, fx, fy = draws(len(batch), **kwargs)
    if teams is None:  # every car keeps its own colour, wherever it lands
        teams = (batch.physical_states[:, 0, aug.team_cols] == 1).gather(1, perm)
    return aug.apply(batch, perm, teams, fx, fy)


def quaternion_matrix(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) [x, y, z, w] -> (..., 3, 3), the rotation v -> q v q*."""
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def test_a_mirror_reflects_every_vector_rotation_and_pseudovector():
    aug = augment()
    batch = make_batch(t=6, n_groups=2)
    rehand = torch.diag(torch.tensor([1.0, -1.0, 1.0]))  # the body's side axis
    for axis, flip in (("x", {"flip_x": True}), ("y", {"flip_y": True})):
        mirror = torch.eye(3)
        mirror["xyz".index(axis), "xyz".index(axis)] = -1.0
        out = apply(aug, batch, **flip).physical_states
        for entity in ["ball"] + [f"cars.{i}" for i in range(4)]:
            for quantity in ("location", "velocity"):
                cols = [COL[f"{entity}.{quantity}.{c}"] for c in "xyz"]
                torch.testing.assert_close(
                    out[..., cols], batch.physical_states[..., cols] @ mirror
                )
            cols = [COL[f"{entity}.angular_velocity.{c}"] for c in "xyz"]
            torch.testing.assert_close(out[..., cols], -(batch.physical_states[..., cols] @ mirror))
            cols = [COL[f"{entity}.rotation.{c}"] for c in "xyzw"]
            mirrored = mirror @ quaternion_matrix(batch.physical_states[..., cols]) @ rehand
            torch.testing.assert_close(quaternion_matrix(out[..., cols]), mirrored)
        # Twice is the identity.
        again = apply(aug, apply(aug, batch, **flip), **flip).physical_states
        torch.testing.assert_close(again, batch.physical_states)


def heading_speed(states: torch.Tensor) -> torch.Tensor:
    """forward . velocity of every car: how fast it drives along its own nose."""
    out = []
    for s in range(4):
        q = states[..., [COL[f"cars.{s}.rotation.{c}"] for c in "xyzw"]]
        v = states[..., [COL[f"cars.{s}.velocity.{c}"] for c in "xyz"]]
        out.append((quaternion_matrix(q)[..., :, 0] * v).sum(-1))
    return torch.stack(out, -1)


def test_a_mirrored_car_still_drives_forwards():
    """forward . velocity is a scalar: no mirror may change it. The conjugation M R M would
    turn every car around against its own motion under the x mirror."""
    aug = augment()
    batch = make_batch(t=6, n_groups=2)
    real = heading_speed(batch.physical_states)
    for flip in ({"flip_x": True}, {"flip_y": True}, {"flip_x": True, "flip_y": True}):
        mirrored = heading_speed(apply(aug, batch, **flip).physical_states)
        torch.testing.assert_close(mirrored, real)


def test_a_lone_mirror_swaps_the_keys_and_the_y_mirror_the_scores():
    aug = augment()
    batch = make_batch(t=6, n_groups=2)
    keys = batch.actions.key_presses
    scores = batch.physical_states[..., aug.score_cols]
    a, d, q, e = (KEYS.index(k) for k in "ADQE")

    for flip in ({"flip_x": True}, {"flip_y": True}):
        out = apply(aug, batch, **flip)
        swapped = out.actions.key_presses
        assert torch.equal(swapped[..., [a, d, q, e]], keys[..., [d, a, e, q]])
        assert torch.equal(swapped[..., [0, 2, 6, 7, 8]], keys[..., [0, 2, 6, 7, 8]])
    out = apply(aug, batch, flip_x=True, flip_y=True)
    assert torch.equal(out.actions.key_presses, keys)

    assert torch.equal(apply(aug, batch, flip_x=True).physical_states[..., aug.score_cols], scores)
    for flip in ({"flip_y": True}, {"flip_x": True, "flip_y": True}):
        out = apply(aug, batch, **flip).physical_states[..., aug.score_cols]
        assert torch.equal(out, scores.flip(-1))


def test_shuffled_slots_keep_every_car_with_its_actions(tmp_path):
    model = PhysicalWorldModel(tiny_config())
    aug = augment()
    batch = make_batch(t=6, n_groups=2)
    raw, _, routed = model.prepare_batch(batch)
    ego = model._ego_conditioned.clone()

    perm = [2, 0, 3, 1]
    out = apply(aug, batch, perm=perm)
    raw_out, _, routed_out = model.prepare_batch(out)
    head = model.game_dim + model.ball_dim

    def car(x, s):
        return x[..., head + s * model.player_dim : head + (s + 1) * model.player_dim]

    # Slot s now holds the car that was in slot perm[s], actions and ego flag included.
    for s, source in enumerate(perm):
        torch.testing.assert_close(car(raw_out, s), car(raw, source))
        assert torch.equal(routed_out[:, :, s], routed[:, :, source])
        assert torch.equal(model._ego_conditioned[:, s], ego[:, source])
    torch.testing.assert_close(raw_out[..., :head], raw[..., :head])


def test_colours_are_held_for_the_clip_and_touch_nothing_else():
    aug = augment()
    batch = make_batch(t=6, n_groups=2)
    teams = torch.tensor([[True, True, True, False], [False, False, False, False]])
    out = apply(aug, batch, teams=teams).physical_states
    assert torch.equal(out[..., aug.team_cols], teams[:, None, :].float().expand(2, 6, 4))
    keep = [i for i in range(out.shape[-1]) if i not in aug.team_cols]
    torch.testing.assert_close(out[..., keep], batch.physical_states[..., keep])


def test_forward_draws_every_symmetry():
    torch.manual_seed(0)
    aug = augment()
    batch = make_batch(t=2, n_groups=1)
    batch.physical_states = batch.physical_states.repeat(1024, 1, 1)
    batch.actions.key_presses = batch.actions.key_presses.repeat(1024, 1, 1)
    batch.actions.batch_size = 1024 * 4
    out = aug(batch.clone())

    pid = out.physical_states[:, 0, [COL[f"cars.{i}.player_id"] for i in range(4)]]
    assert len({tuple(row) for row in pid.tolist()}) == 24
    team = out.physical_states[:, 0, aug.team_cols]
    assert len({tuple(row) for row in team.tolist()}) == 16
    ball_x = out.physical_states[:, 0, COL["ball.location.x"]]
    ball_y = out.physical_states[:, 0, COL["ball.location.y"]]
    assert len({(x > 0, y > 0) for x, y in zip(ball_x.tolist(), ball_y.tolist())}) == 4


def test_half_turn_swaps_the_teams_and_turns_the_pitch_half_a_turn():
    aug = MatchAugment(["cars.is_local"], KEYS, mode="half_turn")
    batch = make_batch(t=6, n_groups=8)
    before = batch.physical_states.clone()
    keys_before = batch.actions.key_presses.clone()
    torch.manual_seed(0)
    out = aug(batch.clone())
    turn = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))  # half a turn about z
    turned = (out.physical_states != before).flatten(1).any(1)
    assert 0 < int(turned.sum()) < len(turned)
    torch.testing.assert_close(out.actions.key_presses, keys_before)  # a rotation keeps the keys
    for g in range(len(batch)):
        new, old = out.physical_states[g], before[g]
        if not turned[g]:
            continue
        for slot, source in enumerate((2, 3, 0, 1)):
            assert bool((new[:, COL[f"cars.{slot}.team"]] == float(slot >= 2)).all())
            for quantity in ("location", "velocity"):
                cols = [COL[f"cars.{slot}.{quantity}.{c}"] for c in "xyz"]
                src = [COL[f"cars.{source}.{quantity}.{c}"] for c in "xyz"]
                torch.testing.assert_close(new[:, cols], old[:, src] @ turn)
            cols = [COL[f"cars.{slot}.angular_velocity.{c}"] for c in "xyz"]
            src = [COL[f"cars.{source}.angular_velocity.{c}"] for c in "xyz"]
            torch.testing.assert_close(new[:, cols], old[:, src] @ turn)
            cols = [COL[f"cars.{slot}.rotation.{c}"] for c in "xyzw"]
            src = [COL[f"cars.{source}.rotation.{c}"] for c in "xyzw"]
            torch.testing.assert_close(
                quaternion_matrix(new[:, cols]), turn @ quaternion_matrix(old[:, src])
            )
        scores = [COL["game.score_blue"], COL["game.score_orange"]]
        torch.testing.assert_close(new[:, scores], old[:, scores].flip(-1))
