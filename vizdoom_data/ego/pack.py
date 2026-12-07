"""Pack generated episodes into the project's webdataset layout (mirrors role_multi_260605_576p_20fps):

    <dst>/<name>_{train,val,test}/dataset_XXXX.tar   members <key>.mp4, <key>.jsonl, <key>.physics.jsonl.gz
    <dst>/<name>_{train,val,test}/index.json         {"total_samples", "entries": [...]}
    <dst>/<name>_maps/<map>.json                      static geometry per map
    <dst>/<name>_episodes.jsonl                       every episode's meta.json, one per line

Splits are by episode index (the plans are i.i.d., so an index range is a random sample):
test = idx < n_test, val = n_test <= idx < n_test + n_val, train = the rest. The full dataset reuses the
pilot's indices 0..n_test+n_val-1, so its test set is the pilot's.

    python -m ego.pack --src GEN_OUT [--src GEN_OUT2] --dst DIR --name vizdoom_v1 --n_test 60 --n_val 30
"""

import argparse
import glob
import json
import multiprocessing
import os
import shutil
import tarfile


def add(tar, path, arcname):
    info = tar.gettarinfo(path, arcname)
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.mode = 0o644
    with open(path, "rb") as f:
        tar.addfile(info, f)


def write_shard(job):
    d, shard, ms = job
    if os.path.exists(f"{d}/{shard}"):
        return shard  # resumable: a finished shard is never rewritten
    tmp = f"{d}/.{shard}.part"
    with tarfile.open(tmp, "w") as tar:
        for m in ms:
            base = f"{m['_src']}/episodes/{m['key']}"
            for ext in (".mp4", ".jsonl", ".physics.jsonl.gz"):
                add(tar, base + ext, m["key"] + ext)
    os.replace(tmp, f"{d}/{shard}")
    return shard


def entry(meta, shard):
    return dict(
        duration=meta["frames"] / meta["fps"],
        frames=meta["frames"],
        audio_duration=0.0,
        key=meta["key"],
        n_actions=meta["frames"],
        shard=shard,
        has_physics=True,
        physics_coverage=1.0,
        gi_metadata=dict(
            match_id=meta["key"],
            arena=meta["map"],
            team=0,
            player_id=0,
            match_size=1,
            fps=meta["fps"],
            width=meta["width"],
            height=meta["height"],
            ego=meta["ego"]["name"],
            ego_kind=meta["ego"]["kind"],
            ego_eps=meta["ego"].get("eps", 0.0),
            bots=[b["name"] for b in meta["bots"]],
            gen_seed=meta["gen_seed"],
            idx=meta["idx"],
            split=None,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--name", default="vizdoom_v1")
    p.add_argument("--n_test", type=int, default=60)
    p.add_argument("--n_val", type=int, default=30)
    # Every rank (x dataloader worker) needs shards of its own: many small shards, and one episode
    # per shard in the held-out splits (60 test episodes -> 60 shards for up to 16 ranks).
    p.add_argument("--per_shard", type=int, default=4)
    p.add_argument("--per_shard_eval", type=int, default=1)
    p.add_argument("--procs", type=int, default=16)
    p.add_argument(
        "--max_idx", type=int, default=None, help="only episodes with idx < max_idx (the pilot)"
    )
    a = p.parse_args()
    metas = []
    for src in a.src:
        for f in sorted(glob.glob(f"{src}/episodes/*.meta.json")):
            m = json.load(open(f))
            m["_src"] = src
            if a.max_idx is not None and m["idx"] >= a.max_idx:
                continue
            if m.get("discard"):
                print("discarded (storm-cut below 1 min):", m["key"])
                continue
            metas.append(m)
    keys = [m["key"] for m in metas]
    assert len(keys) == len(set(keys)), "duplicate episode keys across sources"
    splits = {"test": [], "val": [], "train": []}
    for m in sorted(metas, key=lambda m: (m["gen_seed"], m["idx"])):
        s = "test" if m["idx"] < a.n_test else ("val" if m["idx"] < a.n_test + a.n_val else "train")
        splits[s].append(m)
    os.makedirs(a.dst, exist_ok=True)
    for split, ms in splits.items():
        d = f"{a.dst}/{a.name}_{split}"
        os.makedirs(d, exist_ok=True)
        entries = []
        ps = a.per_shard if split == "train" else a.per_shard_eval
        jobs = []
        for i in range(0, len(ms), ps):
            shard = f"dataset_{i // ps:04d}.tar"
            jobs.append((d, shard, ms[i : i + ps]))
            for m in ms[i : i + ps]:
                e = entry(m, shard)
                e["gi_metadata"]["split"] = split
                entries.append(e)
        with multiprocessing.Pool(a.procs) as pool:
            for _ in pool.imap_unordered(write_shard, jobs):
                pass
        json.dump(dict(total_samples=len(entries), entries=entries), open(f"{d}/index.json", "w"))
        h = sum(m["frames"] for m in ms) / 17.5 / 3600
        print(f"{split}: {len(ms)} episodes, {h:.1f} h, {(len(ms) + ps - 1) // ps} shards -> {d}")
    md = f"{a.dst}/{a.name}_maps"
    os.makedirs(md, exist_ok=True)
    for src in a.src:
        for f in glob.glob(f"{src}/maps/*.json"):
            shutil.copy(f, md)
    with open(f"{a.dst}/{a.name}_episodes.jsonl", "w") as f:
        for m in metas:
            m = dict(m)
            m.pop("_src")
            f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
