"""From generated trajectories to the webdataset shards the world-model loaders read.

    pack    one `rlsynth gen --actions` output dir -> size-bounded shards + index.json
    mix     several packed generation runs, by game profile -> one training index (+ test split)
    mixed   two indices -> one 50/50-by-frames index, the total held at the smaller parent's

All three are stdlib-only and write symlinks or tars, never copies of the data:

    python -m rlsynth.shards.pack  --states out/states --out out/shards --workers 30
    python -m rlsynth.shards.mix   --root <generation runs> --out <mix dir> --profile all_normal:36
    python -m rlsynth.shards.mixed --a <index.json> --b <index.json> --out <mix dir>
"""
