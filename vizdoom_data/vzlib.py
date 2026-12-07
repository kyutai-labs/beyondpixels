import math
import os

import vizdoom as vzd

SC = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
B = vzd.Button
BUTTONS = [
    B.MOVE_FORWARD,
    B.MOVE_BACKWARD,
    B.MOVE_LEFT,
    B.MOVE_RIGHT,
    B.TURN_LEFT,
    B.TURN_RIGHT,
    B.ATTACK,
    B.USE,
    B.SPEED,
    B.SELECT_NEXT_WEAPON,
    B.SELECT_PREV_WEAPON,
]
RES = {"320x240": vzd.ScreenResolution.RES_320X240, "640x480": vzd.ScreenResolution.RES_640X480}


def make_game(
    wad="freedoom2.wad",
    map_="map01",
    res="320x240",
    bots=6,
    hud=True,
    ticrate=35,
    seed=1,
    visible=False,
    skill=3,
    timelimit_min=10,
    extra_args="",
    objects=True,
    extra_vars=(),
):
    g = vzd.DoomGame()
    g.set_doom_game_path(os.path.join(os.path.dirname(vzd.__file__), wad))
    if wad == "cig":  # cig.wad scenario
        g.set_doom_scenario_path(os.path.join(SC, "cig.wad"))
        g.set_doom_game_path(os.path.join(os.path.dirname(vzd.__file__), "freedoom2.wad"))
    g.set_doom_map(map_)
    g.set_screen_resolution(RES[res])
    g.set_screen_format(vzd.ScreenFormat.RGB24)
    g.set_window_visible(visible)
    g.set_mode(vzd.Mode.PLAYER)
    g.set_render_hud(hud)
    g.set_render_weapon(True)
    g.set_render_crosshair(False)
    g.set_render_decals(True)
    g.set_render_particles(True)
    g.set_render_messages(False)
    g.set_objects_info_enabled(objects)
    g.set_sectors_info_enabled(objects)
    g.set_available_buttons(BUTTONS)
    g.set_available_game_variables(
        [
            vzd.GameVariable.HEALTH,
            vzd.GameVariable.ARMOR,
            vzd.GameVariable.SELECTED_WEAPON,
            vzd.GameVariable.SELECTED_WEAPON_AMMO,
            vzd.GameVariable.POSITION_X,
            vzd.GameVariable.POSITION_Y,
            vzd.GameVariable.POSITION_Z,
            vzd.GameVariable.ANGLE,
            vzd.GameVariable.VELOCITY_X,
            vzd.GameVariable.VELOCITY_Y,
            vzd.GameVariable.VELOCITY_Z,
            vzd.GameVariable.FRAGCOUNT,
            vzd.GameVariable.DEATHCOUNT,
            vzd.GameVariable.DEAD,
            vzd.GameVariable.PLAYER_NUMBER,
            vzd.GameVariable.PLAYER_COUNT,
            vzd.GameVariable.AMMO2,
            vzd.GameVariable.AMMO3,
            vzd.GameVariable.AMMO5,
            *extra_vars,
        ]
    )
    g.set_episode_timeout(int(timelimit_min * 60 * 35) + 10)
    g.set_episode_start_time(10)
    g.set_doom_skill(skill)
    g.set_seed(seed)
    g.set_ticrate(ticrate)
    g.add_game_args(
        f"-host 1 -deathmatch +timelimit {timelimit_min} +sv_forcerespawn 1 +sv_noautoaim 1 "
        f"+sv_respawnprotect 1 +sv_spawnfarthest 1 +sv_nocrouch 1 +viz_nocheat 0 {extra_args}"
    )
    g.add_game_args("+name Ego +colorset 0")
    g.init()
    for _ in range(bots):
        g.send_game_command("addbot")
    return g


def state_dict(g):
    s = g.get_state()
    objs = [
        (
            o.id,
            o.name,
            o.position_x,
            o.position_y,
            o.position_z,
            o.velocity_x,
            o.velocity_y,
            o.velocity_z,
            o.angle,
        )
        for o in s.objects
    ]
    return s, objs


NB = len(BUTTONS)
IDX = {
    n: i for i, n in enumerate(["F", "Bk", "L", "R", "TL", "TR", "ATK", "USE", "SPD", "NW", "PW"])
}


class Heuristic:
    """Scripted ego: chase+shoot nearest player, wander otherwise; stuck -> random turn. Parameters give diversity."""

    def __init__(
        self, rng, aggr=0.8, strafe=0.5, turn_noise=0.1, wander_turn=0.03, use_cheat_aim=True
    ):
        self.r = rng
        self.aggr = aggr
        self.strafe = strafe
        self.tn = turn_noise
        self.wt = wander_turn
        self.last = None
        self.stuck = 0
        self.turning = 0
        self.sdir = 0
        self.sleft = 0

    def act(self, s, ego_pos, ego_ang):
        a = [0] * NB
        ex, ey = ego_pos
        tgt = None
        best = 1e18
        for o in s.objects or []:
            if o.category == "Player" or o.name == "DoomPlayer":
                if (
                    o.name == "DoomPlayer"
                    and abs(o.position_x - ex) < 1e-3
                    and abs(o.position_y - ey) < 1e-3
                ):
                    continue
                d = (o.position_x - ex) ** 2 + (o.position_y - ey) ** 2
                if d < best:
                    best, tgt = d, o
        if self.last is not None and (ex - self.last[0]) ** 2 + (ey - self.last[1]) ** 2 < 0.5:
            self.stuck += 1
        else:
            self.stuck = 0
        self.last = (ex, ey)
        if self.stuck > 6 and self.turning <= 0:
            self.turning = int(self.r.integers(8, 25))
            self.tdir = int(self.r.integers(0, 2))
        if self.turning > 0:
            self.turning -= 1
            a[IDX["TL"] if self.tdir else IDX["TR"]] = 1
            a[IDX["F"]] = 1
            return a
        a[IDX["F"]] = 1
        if tgt is not None and self.r.random() < self.aggr:
            ang = math.degrees(math.atan2(tgt.position_y - ey, tgt.position_x - ex))
            diff = (ang - ego_ang + 180) % 360 - 180
            if abs(diff) > 4:
                a[IDX["TL"] if diff > 0 else IDX["TR"]] = 1
            if abs(diff) < 15 and best < 1500**2:
                a[IDX["ATK"]] = 1
            if self.sleft <= 0:
                self.sdir = int(self.r.integers(-1, 2)) if self.r.random() < self.strafe else 0
                self.sleft = int(self.r.integers(5, 20))
            self.sleft -= 1
            if self.sdir:
                a[IDX["L"] if self.sdir < 0 else IDX["R"]] = 1
        else:
            if self.r.random() < self.wt:
                a[IDX["TL"] if self.r.random() < 0.5 else IDX["TR"]] = 1
        if self.r.random() < self.tn:
            a[IDX["TL"] if self.r.random() < 0.5 else IDX["TR"]] = 1
        if self.r.random() < 0.01:
            a[IDX["NW"]] = 1
        return a


def step(g, a, skip=1):
    """Advance skip tics with action a; respawn ego if it died. Returns (state or None, died)."""
    g.make_action(a, skip)
    died = False
    if (
        g.is_episode_finished()
    ):  # timeout or +timelimit (a dead ego does NOT finish a -host 1 episode)
        return None, False
    if g.is_player_dead() or g.get_state() is None:
        g.respawn_player()
        g.make_action([0] * NB, 1)
        died = True
        if g.is_episode_finished():
            return None, died
    return g.get_state(), died
