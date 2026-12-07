"""App. F, sampler settings (SCWM and VWM rows): one sampler setting at a time from each model's
default, under the Table 1 protocol at sampling seeds 0-2.

Inputs:  the Table 1 SCWM (transition model + renderer); vwm_seeds.py's seed-1234 run at 250k
         (training seed A).
Outputs: <run>/results.json per arm and seed.
Compute: ~16 GPU-h per arm and seed (1 node); 17 arms x 3 seeds.

    SCWM  default (10 steps, cache re-noise 0); steps 20, 40; guidance 1.0, 1.5, 3.0;
          re-noise none (reuse the last sampler step), 0.1
    VWM   default (10 steps, re-noise 0); steps 20, 40; re-noise none, 0.1, 0.2

GUIDANCE: the paper's guidance rows were produced while the protocol's rollout pinned the
renderer's guidance to 1, so those arms equal the default (9.62-9.63 gFID). This code applies
`--cfg-scale`, so rerunning them measures real guidance, which is what decoder_study.py's
FID_STAGE=sampler arms (cfg 1.5 / 2 / 3) report: it does not change gFID either.
"""

from _paper import EVAL_SEEDS, checkpoint, grid, parent, torchrun

SCWM = {
    "checkpoint": checkpoint("renderer_ego_ball_rope"),
    "wm-checkpoint": checkpoint("transition_tf_delta"),
    "actions": "ego",
}
VWM = {"checkpoint": parent("vwm_seed1234"), "video-wm": True}

arms = {
    "scwm_default": {**SCWM, "wandb-name": "sampler-scwm-default"},
    "vwm_default": {**VWM, "wandb-name": "sampler-vwm-default"},
}
for n in (20, 40):
    arms[f"scwm_steps{n}"] = {**SCWM, "n-steps": n, "wandb-name": f"sampler-scwm-steps{n}"}
    arms[f"vwm_steps{n}"] = {**VWM, "n-steps": n, "wandb-name": f"sampler-vwm-steps{n}"}
for c in (1.0, 1.5, 3.0):
    arms[f"scwm_cfg{c}"] = {**SCWM, "cfg-scale": c, "wandb-name": f"sampler-scwm-cfg{c}"}
for z in ("none", 0.1):
    arms[f"scwm_noise{z}"] = {**SCWM, "noise-level": z, "wandb-name": f"sampler-scwm-noise{z}"}
for z in ("none", 0.1, 0.2):
    arms[f"vwm_noise{z}"] = {**VWM, "noise-level": z, "wandb-name": f"sampler-vwm-noise{z}"}

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "clips": "test",
    "arm": arms,
    "seed": EVAL_SEEDS,
    "wandb-group": "paper_sampler_sweep",
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_physical_wm_renderer.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
