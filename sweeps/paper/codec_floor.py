"""Codec floor (5.87 / 30.3; App. E and Table 8): the codec's reconstruction of the 240
test clips, scored like a rollout.

Inputs:  the codec (taken from the Table 1 DSWM checkpoint, which embeds it).
Outputs: <run>/results.jsonl per decode mode.
Compute: one 8-GPU job per mode, < 1 h; deterministic.

scripts/eval_codec_floor.py with the whole-clip decode and the streamed 16-latent window decode
every rollout uses (`window`, the 5.87 / 30.3 row). Through the GAN decoder: decoder_study.py
FID_STAGE=dec_floor.
"""

from _paper import checkpoint, grid, torchrun

sweep = {
    "output": "{{launcheon.exp.log_dir}}/results.jsonl",
    "checkpoint": checkpoint("dswm_rel_rope"),
    "decode": ["whole", "window"],
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/eval_codec_floor.py"),
    sweep,
    num_nodes=1,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
