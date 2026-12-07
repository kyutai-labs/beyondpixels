"""Symmetries of a Rocket League match, drawn at random per sample as training augmentation.

A match reads the same whichever slot each car is stored in, whichever colour each car is
painted, and mirrored across either axis of the pitch. On the loader's raw rows (before
normalization) a mirror M negates the mirrored component of every position and velocity and
the other two components of every angular velocity (a pseudovector). An orientation R
becomes M R D: the world mirrored, and the body's side axis re-handed by D = diag(1, -1, 1),
because the mirror image of a car is the same lateral-symmetric car - so a mirrored car
still drives forwards. Written on quaternions that is q' = i q j for the x mirror and
q' = j q j for the y mirror. A lone mirror also reverses handedness, so the left/right keys
swap (A<->D, Q<->E); the y mirror swaps the goals, and with them the two scores. Both
mirrors together are a half turn, which keeps the keys.

Only the states carry the slot order: the actions arrive per perspective (ascending
player_id) and the model routes them by the player_id columns, which move with their car.

`mode="half_turn"` draws only the half turn, on half the samples, and keeps the canonical
(team, player_id) slot order: the two teams swap slots and colours (slots 0-1 are team 0 again)
and the scores swap. Every car then plays from both ends of the pitch and in both slot pairs,
which is what puts the RoLeSynth duels' ability players (always team 1, slots 2-3) into slots
0-1, where a serving ego car sits.
"""

import torch
from torch import nn

from data.batch import Batch
from data.physical_states import N_CARS, PhysicalStateSpec

MIRRORED_KEYS = (("A", "D"), ("Q", "E"))


class MatchAugment(nn.Module):
    def __init__(
        self,
        exclude_physical_states: list[str],
        valid_keys: list[str],
        schema: str | None = None,
        mode: str = "all",
    ):
        super().__init__()
        assert mode in ("all", "half_turn"), mode
        self.mode = mode
        spec = PhysicalStateSpec(exclude_physical_states, schema=schema)
        names = spec.field_names
        cars = [cols for name, cols in spec.entity_index_groups() if name.startswith("cars.")]
        self.team_cols = [names.index(f"cars.{i}.team") for i in range(N_CARS)]
        self.score_cols = [names.index(f"game.score_{team}") for team in ("blue", "orange")]

        sign_x, sign_y = torch.ones(len(names)), torch.ones(len(names))
        for i, name in enumerate(names):
            field, _, component = name.rpartition(".")
            quantity = field.rsplit(".", 1)[-1]
            if quantity in ("location", "velocity"):
                sign_x[i] = -1.0 if component == "x" else 1.0
                sign_y[i] = -1.0 if component == "y" else 1.0
            elif quantity == "angular_velocity":
                sign_x[i] = -1.0 if component in ("y", "z") else 1.0
                sign_y[i] = -1.0 if component in ("x", "z") else 1.0
            elif quantity == "rotation":  # j q j; the x mirror permutes components instead
                sign_y[i] = -1.0 if component in ("x", "z") else 1.0
        key_swap = list(range(len(valid_keys)))
        for left, right in MIRRORED_KEYS:
            i, j = valid_keys.index(left), valid_keys.index(right)
            key_swap[i], key_swap[j] = j, i

        self.register_buffer("car_cols", torch.tensor(cars), persistent=False)  # (P, C)
        self.register_buffer(
            "quat_cols", torch.tensor(spec.quaternion_index_groups()), persistent=False
        )  # (Q, 4) [x, y, z, w]
        self.register_buffer("sign_x", sign_x, persistent=False)
        self.register_buffer("sign_y", sign_y, persistent=False)
        self.register_buffer("key_swap", torch.tensor(key_swap), persistent=False)

    def forward(self, batch: Batch) -> Batch:
        b, device = len(batch), batch.physical_states.device
        if self.mode == "half_turn":
            turn = torch.rand(b, device=device) < 0.5
            identity = torch.arange(N_CARS, device=device)
            swapped = torch.tensor([2, 3, 0, 1], device=device)
            perm = torch.where(turn[:, None], swapped, identity)
            teams = (identity >= 2).expand(b, N_CARS)
            return self.apply(batch, perm, teams, turn, turn)
        perm = torch.rand(b, N_CARS, device=device).argsort(dim=1)
        teams = torch.rand(b, N_CARS, device=device) < 0.5
        flip_x = torch.rand(b, device=device) < 0.5
        flip_y = torch.rand(b, device=device) < 0.5
        return self.apply(batch, perm, teams, flip_x, flip_y)

    def apply(
        self,
        batch: Batch,
        perm: torch.Tensor,
        teams: torch.Tensor,
        flip_x: torch.Tensor,
        flip_y: torch.Tensor,
    ) -> Batch:
        """(B, P) slot permutation - new slot s holds old slot perm[s] -, (B, P) bool team
        colours, (B,) bool mirrors. Modifies the batch in place and returns it."""
        states = batch.physical_states
        b, t, d = states.shape
        index = torch.arange(d, device=states.device).expand(b, d).clone()
        index[:, self.car_cols] = self.car_cols[perm]
        states = states.gather(-1, index[:, None, :].expand(b, t, d))

        states[..., self.team_cols] = teams[:, None, :].to(states.dtype)

        sign = torch.where(flip_x[:, None], self.sign_x, 1.0) * torch.where(
            flip_y[:, None], self.sign_y, 1.0
        )
        states = states * sign[:, None, :]
        q = states[..., self.quat_cols]  # (B, T, Q, 4)
        x, y, z, w = q.unbind(-1)
        i_q_j = torch.stack([-y, -x, w, z], dim=-1)
        states[..., self.quat_cols] = torch.where(flip_x[:, None, None, None], i_q_j, q)
        scores = states[..., self.score_cols]
        states[..., self.score_cols] = torch.where(flip_y[:, None, None], scores.flip(-1), scores)

        key_presses = batch.actions.key_presses  # (B * P, T, K), perspectives adjacent
        mirrored = (flip_x ^ flip_y).repeat_interleave(N_CARS)
        batch.actions.key_presses = torch.where(
            mirrored[:, None, None], key_presses[..., self.key_swap], key_presses
        )
        batch.physical_states = states
        return batch
