"""The SCWM live game's transition model with the RoLeSynth abilities: a w256 ladder rung that
also knows MagnetKey and HoverKey, so the browser game (the kyutai/SCWM_live_game Space) can let
the player use them.

Inputs:  the corpus states, App. H.1's zoo2_abilities mix (rolesynth_data.py, stage ability_mixes).
Outputs: <run>/checkpoint-50000/.
Compute: 1 node x ~3-4 h (the w256 ladder run took 2 h 54 min) ~ 30 GPU-h.

THE RECIPE IS fig3_transition_ladder.py's w256 arm (Table 1's 10 fps tf_delta recipe at 256 wide,
12.9M parameters, the model the Space runs), so the game's ONNX export path is unchanged, with
four changes, each needed for a player to use an ability:

- data: RoSc + zoo2_abilities, 50/50 by frames, all of the ability mix (rlsynth.shards.mixed
  --whole-smaller). The corpus half keeps normal play as the game model has it (the game starts
  from real held-out windows); zoo2_abilities is App. H.1's ability arm data (zoo2_lobby,
  zoo2_bedlam, zoo2_magnet_duel, zoo2_hover_duel).
- the 21-key vocabulary (MagnetKey = index 19, HoverKey = 20, appended after the game's 19) and
  the ability car fields in the state (data.physical_states.ROCKET_LEAGUE_ABILITIES:
  is_using_magnet, magnet_time, magnet_cooldown, is_hovering, hover_time, hover_cooldown, 0 in
  the corpus). Their stats are measured on the duels; every other column keeps the w256 model's
  stats file (physical_state_stats_v8_10fps), see extend_stats_with_abilities.py.
- conditioned_car=random: ego-only conditioning as in the game, but on a random car per match,
  not the lowest player_id - a duel's ability players are never that car.
- run.augment=half_turn: the duels' ability players are always team 1 (slots 2-3) and the game's
  player is slot 0, so half the matches are turned half a turn with the teams swapped (canonical
  slot order kept): the abilities are then also used from slots 0-1.

    cd <repo> && LOG_ROOT=... DATA_ROOT=... PARTITION=... uv run python sweeps/paper/scwm_abilities_game.py cmd
"""

import fig3_transition_ladder
from _paper import _HEADER, CFG, CORPUS_TEST, LOG_ROOT, grid, torchrun

HERE = f"{LOG_ROOT}/scwm_abilities_game"
#: corpus train + every zoo2_abilities clip, 50/50 by frames (rlsynth.shards.mixed --whole-smaller)
MIX = f"{HERE}/corpus_plus_zoo2_abilities/index.json"
#: physical_state_stats_v8_10fps + the ability fields (extend_stats_with_abilities.py --stride 2)
STATS = f"{HERE}/stats/physical_state_stats_v8_10fps_abilities.safetensors"
WIDTH = 256

ladder = fig3_transition_ladder.sweep
sweep = {
    **{k: v for k, v in ladder.items() if k != "wandb.group"},
    "dataset": "rosc_rolesynth_abilities",
    "dataset.train_webdataset_index": MIX,
    "dataset.test_webdataset_index": CORPUS_TEST,
    f"{CFG}.state_schema": "rocket_league_abilities",
    f"{CFG}.action_dim": 21,
    f"{CFG}.stats_path": STATS,
    f"{CFG}.conditioned_car": "random",
    "run.augment": "half_turn",
    # no renderer reads the ability state: the evals are this file's eval scripts, not the
    # in-training downstream jobs
    "metrics.downstream_eval": False,
    "arm": {
        f"w{WIDTH}": {
            "wandb.name": f"scwm-abilities-game-{WIDTH}w",
            f"{CFG}.hidden_dim": WIDTH,
        }
    },
    "wandb.group": "scwm_abilities_game",
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/train_physical_world_model.py"),
    sweep,
    slurm_header=f"#SBATCH --time=05:00:00\n{_HEADER}",
)


def checkpoint(step: int = 50_000) -> str:
    return f"{next(iter(EXPERIMENT_GRID)).log_dir}/checkpoint-{step}"


if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
