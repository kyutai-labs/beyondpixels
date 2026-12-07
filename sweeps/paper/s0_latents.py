"""Step 0 (every video model): encodes the corpus once with the codec.

Inputs:  the codec (PAPER_CODEC), the corpus.
Outputs: a latent store per split; point PAPER_TRAIN_LATENTS at the train one.
Compute: ~5 h on 2 nodes for train.

The renderer, the VWM and the DSWM train on these precomputed latents instead of encoding
video in the loop (validation still encodes the test clips). Each GPU encodes every
16th shard; finished shards are skipped, so a requeue resumes. ~5 h for train on 2 nodes.

Point PAPER_TRAIN_LATENTS at the train run's directory afterwards. The codec is _paper.CODEC
(override with PAPER_CODEC to encode with a codec retrained by s0_codec.py).
"""

from _paper import CODEC, CORPUS_TEST, CORPUS_TRAIN, grid, torchrun

sweep = {
    "output-dir": "{{launcheon.exp.log_dir}}",
    "codec-checkpoint": CODEC,
    "split": {"train": {"index": CORPUS_TRAIN}, "test": {"index": CORPUS_TEST}},
    "decode-threads": 24,
    # 128 frames per encoder call runs twice as fast as 256.
    "batch-frames": 128,
}

EXPERIMENT_GRID = grid(
    __file__,
    torchrun("scripts/precompute_renderer_latents.py"),
    sweep,
    num_nodes=2,
    argparse=True,
)

if __name__ == "__main__":
    EXPERIMENT_GRID.fire()
