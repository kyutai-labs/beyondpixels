"""RocketSim as the "real" environment: a batch of flat arenas (scripts/rocketsim_validation/
common.py: floor, ceiling and side walls; no back walls, corners or goals), each seeded from a
start window's last context frame (every car and the ball, as App E.2's rocketsim_replay._seed),
stepped 12 ticks (100 ms at 120 Hz) per 10 fps frame. The ego car takes the policy's keys; the
other three replay their players' recorded keys for the episode's frames (App E.2's key map), so
they move as the humans did until the play diverges.

States come back in the transition model's layout (common.NAMES), so the same observation and
reward code scores both envs. Fields the task never reads (game clock, ball rotation, jump/dodge
timers of the other cars) are carried over from the seed frame.
"""

from __future__ import annotations

import importlib.util  # noqa: E402
import sys
from pathlib import Path

import common as C
import numpy as np
import torch

sys.path.insert(0, str(C.PYDEPS))
_RV = Path(__file__).resolve().parents[1] / "rocketsim_validation"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _RV / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# App E.2's set-up and key map, under names that do not clash with this folder's common.py
init_flat_arena = _load("rocketsim_validation_common", "common.py").init_flat_arena
_replay = _load("rocketsim_validation_replay", "rocketsim_replay.py")
controls, mat_to_quat, quat_to_mat = _replay.controls, _replay.mat_to_quat, _replay.quat_to_mat

TICKS = 12


def _rs():
    import os
    import tempfile

    return init_flat_arena(Path(tempfile.gettempdir()) / f"rs_meshes_{os.getpid()}")


def _q(row: np.ndarray, off: int) -> dict:
    return {"x": row[off], "y": row[off + 1], "z": row[off + 2], "w": row[off + 3]}


class RocketSimBatch:
    """N arenas stepped together; `reset` seeds them, `step` takes the ego's action ids."""

    def __init__(self, n: int):
        rs = self.rs = _rs()
        self.n = n
        # Slots are ordered (team, player_id): 0-1 blue, 2-3 orange. The arenas are built once
        # and re-seeded by every reset (building one costs more than stepping it).
        self.arenas, self.cars = [], []
        for _ in range(n):
            arena = rs.Arena(rs.GameMode.SOCCAR)
            teams = (rs.Team.BLUE, rs.Team.BLUE, rs.Team.ORANGE, rs.Team.ORANGE)
            self.cars.append([arena.add_car(t) for t in teams])
            self.arenas.append(arena)

    def reset(
        self, start_states: torch.Tensor, future_actions: torch.Tensor, ego_slot: torch.Tensor
    ) -> torch.Tensor:
        """start_states (N, D) model layout; future_actions (N, H, P, K) recorded keys from the
        start frame on; ego_slot (N,)."""
        rs = self.rs
        n = len(start_states)
        assert n == self.n
        s = start_states.double().cpu().numpy()
        self.future = future_actions.cpu().numpy().astype(bool)
        self.ego = ego_slot.cpu().numpy()
        self.template = start_states.float().cpu().clone()
        for i in range(n):
            arena, cars = self.arenas[i], self.cars[i]
            for slot in range(C.N_PLAYERS):
                base = C.CAR0 + slot * C.CAR_DIM
                assert int(round(s[i, base + C.OFF["team"]])) == (slot >= 2)
                car = cars[slot]
                st = rs.CarState()
                o = lambda name: base + C.OFF[name]  # noqa: E731
                m = quat_to_mat(_q(s[i], o("rotation.x")))
                st.pos = rs.Vec(*s[i, o("location.x") : o("location.x") + 3])
                st.vel = rs.Vec(*s[i, o("velocity.x") : o("velocity.x") + 3])
                st.ang_vel = rs.Vec(*s[i, o("angular_velocity.x") : o("angular_velocity.x") + 3])
                st.rot_mat = rs.RotMat(rs.Vec(*m[:, 0]), rs.Vec(*m[:, 1]), rs.Vec(*m[:, 2]))
                st.boost = 100.0 * float(s[i, o("boost_amount")])
                st.is_on_ground = bool(s[i, o("is_on_ground")] > 0.5)
                st.has_jumped = bool(s[i, o("has_jumped")] > 0.5)
                st.has_double_jumped = bool(s[i, o("has_double_jumped")] > 0.5)
                st.has_flipped = st.has_jumped and not s[i, o("has_flip")] > 0.5
                st.is_flipping = bool(s[i, o("is_dodging")] > 0.5)
                st.flip_time = float(s[i, o("dodge_time")])
                st.jump_time = float(s[i, o("jump_time")])
                st.is_jumping = False
                car.set_state(st)
                car.set_controls(rs.CarControls())
            b = rs.BallState()
            b.pos = rs.Vec(*s[i, C.BALL_POS])
            b.vel = rs.Vec(*s[i, C.BALL_VEL])
            ang = [C.col(f"ball.angular_velocity.{c}") for c in "xyz"]
            b.ang_vel = rs.Vec(*s[i, ang])
            arena.ball.set_state(b)
        self.t = 0
        self.start_tick = [a.tick_count for a in self.arenas]
        self.hit = np.zeros(n, dtype=bool)
        return self.state()

    def state(self) -> torch.Tensor:
        out = self.template.clone().numpy()
        # fields no policy reads but a world model fed these states does: the game clock runs
        # (down in regulation, up in overtime), the ball turns, the jump/dodge timers advance
        clock, ot = C.col("game.time_remaining"), C.col("game.is_overtime")
        out[:, clock] += np.where(out[:, ot] > 0.5, 1.0, -1.0) * 0.1 * getattr(self, "t", 0)
        ball_rot = [C.col(f"ball.rotation.{c}") for c in "xyzw"]
        ball_ang = [C.col(f"ball.angular_velocity.{c}") for c in "xyz"]
        for i, (arena, cars) in enumerate(zip(self.arenas, self.cars)):
            b = arena.ball.get_state()
            out[i, C.BALL_POS] = b.pos.as_tuple()
            out[i, C.BALL_VEL] = b.vel.as_tuple()
            out[i, ball_ang] = b.ang_vel.as_tuple()
            bm = np.array(
                [b.rot_mat.forward.as_tuple(), b.rot_mat.right.as_tuple(), b.rot_mat.up.as_tuple()]
            ).T
            bq = mat_to_quat(bm)
            out[i, ball_rot] = [bq["x"], bq["y"], bq["z"], bq["w"]]
            for slot, car in enumerate(cars):
                st = car.get_state()
                base = C.CAR0 + slot * C.CAR_DIM
                o = lambda name: base + C.OFF[name]  # noqa: E731
                m = np.array(
                    [
                        st.rot_mat.forward.as_tuple(),
                        st.rot_mat.right.as_tuple(),
                        st.rot_mat.up.as_tuple(),
                    ]
                ).T
                q = mat_to_quat(m)
                out[i, o("location.x") : o("location.x") + 3] = st.pos.as_tuple()
                out[i, o("velocity.x") : o("velocity.x") + 3] = st.vel.as_tuple()
                out[i, o("rotation.x") : o("rotation.x") + 4] = [q["x"], q["y"], q["z"], q["w"]]
                out[i, o("angular_velocity.x") : o("angular_velocity.x") + 3] = (
                    st.ang_vel.as_tuple()
                )
                out[i, o("boost_amount")] = st.boost / 100.0
                out[i, o("is_on_ground")] = float(st.is_on_ground)
                out[i, o("is_supersonic")] = float(st.is_supersonic)
                out[i, o("is_demolished")] = float(st.is_demoed)
                out[i, o("has_jumped")] = float(st.has_jumped)
                out[i, o("has_double_jumped")] = float(st.has_double_jumped)
                out[i, o("has_flip")] = float(not st.has_flipped)
                out[i, o("is_dodging")] = float(st.is_flipping)
                out[i, o("jump_time")] = float(st.jump_time)
                out[i, o("dodge_time")] = float(st.flip_time)
                out[i, o("is_on_wall")] = float(st.is_on_ground and m[2, 2] < 0.7)
        return torch.from_numpy(out)

    def step(self, ego_keys: list[list[str]]) -> torch.Tensor:
        """ego_keys: per arena, the key names the ego holds for this 100 ms frame."""
        rs = self.rs
        h = min(self.t, self.future.shape[1] - 1)
        for i, cars in enumerate(self.cars):
            for slot, car in enumerate(cars):
                if slot == self.ego[i]:
                    keys = set(ego_keys[i])
                else:
                    keys = {k for k, on in zip(C.VALID_KEYS, self.future[i, h, slot]) if on}
                car.set_controls(controls(rs, keys))
        rs.Arena.multi_step(self.arenas, TICKS)
        for i, cars in enumerate(self.cars):
            info = cars[self.ego[i]].get_state().ball_hit_info
            if info.is_valid and info.tick_count_when_hit > self.start_tick[i]:
                self.hit[i] = True
        self.t += 1
        return self.state()
