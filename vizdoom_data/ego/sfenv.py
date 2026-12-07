"""Sample Factory 2 environment for our ego player: deathmatch vs engine bots on Freedoom2 maps.

No network game and no ports: the game is hosted with `-host 1` (ZDoom special-cases a 1-player host and
never opens a socket) and the bots are added with `addbot`. SF's own VizdoomEnvMultiplayer passes
`-port` and probes UDP ports; we override that.

Two action spaces:
  * "ours": our 11 dataset buttons as a factored Tuple of Discretes (see EGO_BUTTONS below);
  * "sf":   SF's doom_action_space_full_discretized() (delta turning + weapon slots), for the released checkpoints.
"""

import copy
from os.path import abspath, dirname, join

import gymnasium as gym
import numpy as np
import vizdoom as vzd
from sample_factory.envs.env_wrappers import PixelFormatChwWrapper, ResizeWrapper
from sf_examples.vizdoom.doom.action_space import doom_action_space_full_discretized
from sf_examples.vizdoom.doom.multiplayer.doom_multiagent import VizdoomEnvMultiplayer
from sf_examples.vizdoom.doom.wrappers.additional_input import DoomAdditionalInput
from sf_examples.vizdoom.doom.wrappers.multiplayer_stats import MultiplayerStatsWrapper
from sf_examples.vizdoom.doom.wrappers.observation_space import SetResolutionWrapper
from sf_examples.vizdoom.doom.wrappers.reward_shaping import (
    REWARD_SHAPING_DEATHMATCH_V0,
    DoomRewardShapingWrapper,
    true_objective_frags,
)

HERE = dirname(abspath(__file__))
VZ = dirname(vzd.__file__)
SF_SCEN = join(
    dirname(abspath(__import__("sf_examples.vizdoom.doom", fromlist=["x"]).__file__)), "scenarios"
)

# Curated Freedoom2 DM maps (ego/mapsurvey.py: DM starts, size, hazards, bot frag rate). Excluded: <=5 DM starts
# (03, 11, 18, 23, 24, 30, 31), damaging floors / many suicides (03, 26, 28, 29), huge or near-zero bot
# encounters (12, 16, 19, 20, 21, 27), boss/secret levels (30, 31, 32). cig map01 needs cig.wad loaded as the
# scenario, which cannot be switched per episode in one game instance, so it is left out.
MAPS_ALL = [
    "map01",
    "map02",
    "map04",
    "map05",
    "map06",
    "map07",
    "map08",
    "map09",
    "map10",
    "map13",
    "map14",
    "map15",
    "map17",
    "map25",
]
MAP_SUBSETS = {
    "all": MAPS_ALL,
    "s1": ["map01", "map02", "map04", "map06", "map08", "map10", "map14"],
    "s2": ["map05", "map07", "map09", "map13", "map15", "map17", "map25"],
}

# Button order in ego_dm.cfg; the factored action space below indexes into it.
EGO_BUTTONS = [
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_RIGHT",
    "MOVE_LEFT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ATTACK",
    "SPEED",
    "USE",
    "SELECT_NEXT_WEAPON",
    "SELECT_PREV_WEAPON",
]


def ego_action_space():
    D = gym.spaces.Discrete
    return gym.spaces.Tuple(
        [
            D(3),  # noop / forward / backward
            D(3),  # noop / strafe right / strafe left
            D(3),  # noop / turn left / turn right
            D(2),  # attack
            D(2),  # speed
            D(2),  # use
            D(3),  # noop / next weapon / prev weapon
        ]
    )


def shaping_scheme(name):
    s = copy.deepcopy(REWARD_SHAPING_DEATHMATCH_V0)
    d = s["delta"]
    if name == "default":
        pass
    elif name == "frags":  # frags/deaths only
        s = dict(delta=dict(FRAGCOUNT=(+1, -1.5), DEATHCOUNT=(-0.75, +0.75)), selected_weapon={})
    elif name == "aggressive":
        d.update(DAMAGECOUNT=(+0.006, -0.006), HITCOUNT=(+0.02, -0.02), DEATHCOUNT=(-0.5, +0.5))
    elif name == "survivor":
        d.update(DEATHCOUNT=(-1.5, +1.5), HEALTH=(+0.01, -0.003), ARMOR=(+0.01, -0.001))
    elif name == "explorer":
        pass  # default + ExplorationBonus wrapper
    else:
        raise ValueError(name)
    return s


class ExplorationBonus(gym.Wrapper):
    """Small reward for entering a new 192-unit cell, reset every life (encourages roaming, not camping)."""

    def __init__(self, env, bonus=0.003, cell=192.0):
        super().__init__(env)
        self.bonus, self.cell = bonus, cell
        self.seen = set()
        self.deaths = None

    def reset(self, **kw):
        self.seen = set()
        self.deaths = None
        return self.env.reset(**kw)

    def step(self, a):
        obs, r, te, tr, info = self.env.step(a)
        if obs is None or "POSITION_X" not in info:
            return obs, r, te, tr, info
        dc = info.get("DEATHCOUNT", 0)
        if dc != self.deaths:
            self.seen = set()
            self.deaths = dc
        c = (int(info["POSITION_X"] // self.cell), int(info["POSITION_Y"] // self.cell))
        if c not in self.seen:
            self.seen.add(c)
            r += self.bonus
        return obs, r, te, tr, info


class EgoDoomEnv(VizdoomEnvMultiplayer):
    """1 learning player + N engine bots, random map / bot count per episode, no ports."""

    def __init__(
        self,
        action_space,
        config_file,
        maps,
        wad="freedoom2",
        bots=(4, 8),
        timelimit=4.0,
        skip_frames=2,
        respawn_delay=0,
        seed=0,
        objects=False,
        hud=True,
        render_mode=None,
    ):
        super().__init__(
            action_space,
            config_file,
            player_id=0,
            num_agents=1,
            max_num_players=1,
            num_bots=bots[1],
            skip_frames=skip_frames,
            async_mode=False,
            respawn_delay=respawn_delay,
            timelimit=timelimit,
            render_mode=render_mode,
        )
        self.maps, self.wad, self.bots_range, self.objects, self.hud = (
            list(maps),
            wad,
            bots,
            objects,
            hud,
        )
        self.map_rng = np.random.default_rng(seed)
        self.current_map = None

    def _pick(self):
        self.current_map = self.maps[int(self.map_rng.integers(len(self.maps)))]
        self.num_bots = int(self.map_rng.integers(self.bots_range[0], self.bots_range[1] + 1))
        return self.current_map

    def _ensure_initialized(self):
        if self.initialized:
            return
        self._create_doom_game(self.mode)
        g = self.game
        if self.wad == "freedoom2":
            g.set_doom_game_path(join(VZ, "freedoom2.wad"))
            g.set_doom_scenario_path("")
        elif self.wad == "dwango5":  # SF stock
            g.set_doom_scenario_path(join(SF_SCEN, "dwango5.wad"))
        g.set_doom_map(self._pick())
        g.set_render_hud(self.hud)
        g.set_objects_info_enabled(self.objects)
        g.set_sectors_info_enabled(self.objects)
        g.add_game_args(
            " ".join(
                [
                    "-host 1",
                    "-deathmatch",
                    "-nomonsters",
                    f"+timelimit {self.timelimit}",
                    "+sv_forcerespawn 1",
                    "+sv_noautoaim 1",
                    "+sv_respawnprotect 1",
                    "+sv_spawnfarthest 1",
                    "+sv_nocrouch 1",
                    "+sv_nojump 1",
                    "+sv_nofreelook 1",
                    "+sv_noexit 1",
                    f"+viz_respawn_delay {self.respawn_delay}",
                    "+viz_nocheat 0",
                    "+name Ego +colorset 0",
                ]
            )
        )
        g.set_episode_timeout(int(self.timelimit * 60 * g.get_ticrate()))
        self._game_init(with_locking=False)
        self.initialized = True

    def reset(self, **kwargs):
        if self.initialized:
            self.game.set_doom_map(self._pick())
        return super().reset(**kwargs)


def make_ego_env(
    cfg,
    env_config=None,
    render_mode=None,
    action="ours",
    stock=False,
    objects=False,
    render_res=None,
):
    """Wrapper stack mirroring sf_examples.vizdoom.doom.doom_utils.make_doom_env_impl."""
    wi = env_config.worker_index if env_config is not None else 0
    vi = env_config.vector_index if env_config is not None else 0
    seed = (cfg.seed or 0) * 100003 + wi * 1009 + vi
    if stock:
        aspace, cfgfile, maps, wad, bots = (
            doom_action_space_full_discretized(),
            join(SF_SCEN, "dwango5_dm_continuous_weap.cfg"),
            ["map01"],
            "dwango5",
            (7, 7),
        )
    else:
        aspace = ego_action_space() if action == "ours" else doom_action_space_full_discretized()
        cfgfile = join(HERE, "ego_dm.cfg" if action == "ours" else "ego_dm_sfbuttons.cfg")
        maps, wad = MAP_SUBSETS[cfg.ego_maps], "freedoom2"
        bots = (cfg.ego_bots_min, cfg.ego_bots_max)
    env = EgoDoomEnv(
        aspace,
        cfgfile,
        maps,
        wad=wad,
        bots=bots,
        timelimit=cfg.ego_timelimit,
        skip_frames=cfg.env_frameskip,
        seed=seed,
        objects=objects,
        render_mode=render_mode,
    )
    env = MultiplayerStatsWrapper(env)
    env = SetResolutionWrapper(env, render_res or "160x120")
    env = ResizeWrapper(env, cfg.res_w, cfg.res_h, grayscale=False)
    env = PixelFormatChwWrapper(env)
    env = DoomAdditionalInput(env)
    env = DoomRewardShapingWrapper(
        env,
        reward_shaping_scheme=shaping_scheme(cfg.ego_shaping if not stock else "default"),
        true_objective_func=true_objective_frags,
    )
    if not stock and cfg.ego_shaping == "explorer":
        env = ExplorationBonus(env)
    return env


def add_ego_args(parser):
    parser.add_argument("--ego_maps", default="all", choices=list(MAP_SUBSETS))
    parser.add_argument(
        "--ego_shaping",
        default="default",
        choices=["default", "frags", "aggressive", "survivor", "explorer"],
    )
    parser.add_argument("--ego_bots_min", default=4, type=int)
    parser.add_argument("--ego_bots_max", default=8, type=int)
    parser.add_argument("--ego_timelimit", default=4.0, type=float, help="minutes per episode")
