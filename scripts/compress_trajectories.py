"""Gzip RoLeSynth data in place: the `<key>.physics` members of shard tars (v6 and earlier pack
them plain), and the loose `states/*.jsonl` files beside them (v7 gzips both itself).

    python scripts/compress_trajectories.py list --roots <trajectories dir>... --out tars.txt \
        [--what tars|loose|both]
    python scripts/compress_trajectories.py run --list tars.txt --log-dir <dir> \\
        [--task I --tasks N] [--workers 16]
    python scripts/compress_trajectories.py check --list tars.txt --log-dir <dir>

`list` finds every shard tar under the roots (symlinked run dirs are not followed, and each real
tar is listed once). `run` rewrites the tars `[I::N]` of the list: every `<key>.physics` member
becomes `<key>.physics.gz` (gzip level 6, mtime 0, the bytes rlsynth's own packer writes), every
other member keeps its header and payload byte for byte, in the same order. The new tar is
written next to the original, read back and checked (same members modulo `.gz`, each payload's
sha256 equal to the original's after decompression, unchanged headers byte-identical), and only
then `os.replace`d over it, so the original path always holds a complete tar and symlinks into
it stay valid. A tar with no plain `.physics` member is already done and is skipped, so a rerun
resumes. One JSON line per tar goes to `<log dir>/task_<I>.jsonl`. `check` counts the log
against the list and confirms on disk that no listed tar still holds a plain `.physics` member.

A list entry that is not a `.tar` is a loose `states/<name>.jsonl`: it becomes `<name>.jsonl.gz`
(written to a temporary name, read back and checked against the original's sha256, renamed into
place, and only then is the plain file removed), one JSON line each. A plain file whose `.gz` is
already there and decompresses to it (a run killed between the two steps) is just removed.

Readers: `data.unified_dataset` (`split_member_name` / `open_member`) reads `<key>.physics.gz`
as the same member as `<key>.physics`, and `rlsynth.shards.pack.open_state` reads a states file
plain or gzipped. Checkouts older than those commits cannot read the result.

Stdlib only, so it runs under any Python >= 3.10 with no environment.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from pathlib import Path

PLAIN, GZ = ".physics", ".physics.gz"
WROTE = ("compressed", "finished")  # statuses of a run that rewrote the entry


def list_tars(roots: list[str]) -> list[str]:
    """Every regular `*.tar` in a `shards/` dir under `roots`, by real path, deduplicated."""
    found = set()
    for root in roots:
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            if os.path.basename(dirpath) != "shards":
                continue
            for f in files:
                p = os.path.join(dirpath, f)
                if f.endswith(".tar") and os.path.isfile(p) and not os.path.islink(p):
                    found.add(os.path.realpath(p))
    return sorted(found)


def list_loose(roots: list[str]) -> list[str]:
    """Every plain regular `*.jsonl` in a `states/` dir under `roots` (symlinks not followed)."""
    found = []
    for root in roots:
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            if os.path.basename(dirpath) != "states":
                continue
            for f in files:
                p = os.path.join(dirpath, f)
                if f.endswith(".jsonl") and os.path.isfile(p) and not os.path.islink(p):
                    found.append(os.path.realpath(p))
    return sorted(set(found))


def _gunzip_sha(path: str) -> tuple[str, int]:
    with gzip.open(path, "rb") as f:
        data = f.read()
    return hashlib.sha256(data).hexdigest(), len(data)


def compress_loose(path: str) -> dict:
    """`<name>.jsonl` -> `<name>.jsonl.gz`, verified before the plain file goes."""
    t0 = time.time()
    gz = path + ".gz"
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(gz)}.compress-tmp")
    out = {"file": path}
    try:
        if os.path.exists(tmp):
            os.unlink(tmp)
        if not os.path.exists(path):
            if os.path.exists(gz):
                out.update(status="done", bytes_after=os.path.getsize(gz))
                return out
            raise FileNotFoundError(path)
        st = os.stat(path)
        with open(path, "rb") as f:
            data = f.read()
        digest = hashlib.sha256(data).hexdigest()
        out.update(bytes_before=st.st_size, sha256=digest)
        if os.path.exists(gz) and _gunzip_sha(gz) == (digest, len(data)):
            out["status"] = "finished"  # the .gz was already in place and verified
        else:
            with open(tmp, "wb") as f:
                f.write(gzip.compress(data, 6, mtime=0))
                f.flush()
                os.fsync(f.fileno())
            if _gunzip_sha(tmp) != (digest, len(data)):
                raise RuntimeError("the gzipped copy does not decompress to the original")
            os.chmod(tmp, st.st_mode & 0o7777)
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.replace(tmp, gz)
            out["status"] = "compressed"
        now = os.stat(path)
        if (now.st_ino, now.st_size, now.st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns):
            raise RuntimeError("the original changed while it was being compressed")
        os.unlink(path)
        out["bytes_after"] = os.path.getsize(gz)
    except Exception as e:  # noqa: BLE001 - logged per file; the plain file is still there
        if os.path.exists(tmp):
            os.unlink(tmp)
        out.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        out["seconds"] = round(time.time() - t0, 2)
    return out


def compress_any(path: str) -> dict:
    return compress_one(path) if path.endswith(".tar") else compress_loose(path)


def _raw(f, start: int, end: int) -> bytes:
    f.seek(start)
    return f.read(end - start)


def _header(fobj, m: tarfile.TarInfo) -> bytes:
    """A member's header blocks (pax extended header included) as stored."""
    return _raw(fobj, m.offset, m.offset_data)


def compress_one(path: str) -> dict:
    t0 = time.time()
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.compress-tmp")
    out = {"tar": path}
    try:
        if os.path.exists(tmp):  # a killed run's leftover; the original was never touched
            os.unlink(tmp)
        st = os.stat(path)
        with tarfile.open(path, "r:") as src:
            members = src.getmembers()
        names = [m.name for m in members]
        n_plain = sum(m.isfile() and m.name.endswith(PLAIN) for m in members)
        out.update(n_members=len(members), bytes_before=st.st_size)
        if n_plain == 0:
            done = any(n.endswith(GZ) for n in names)
            out.update(status="done" if done else "no_physics", bytes_after=st.st_size)
            return out

        # 1. write the new tar next to the original
        digests = []
        with tarfile.open(path, "r:") as src, open(tmp, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as dst:
                for m in src.getmembers():
                    info = copy.copy(m)
                    if not m.isfile():
                        dst.addfile(info)
                        digests.append(None)
                        continue
                    f = src.extractfile(m)
                    assert f is not None
                    data = f.read()
                    digests.append(hashlib.sha256(data).hexdigest())
                    if m.name.endswith(PLAIN):
                        data = gzip.compress(data, 6, mtime=0)
                        info.name = m.name + ".gz"
                        info.size = len(data)
                    dst.addfile(info, io.BytesIO(data))
            raw.flush()
            os.fsync(raw.fileno())

        # 2. read it back and check it against the original, member by member
        with (
            tarfile.open(tmp, "r:") as new,
            tarfile.open(path, "r:") as old,
            open(tmp, "rb") as new_raw,
            open(path, "rb") as old_raw,
        ):
            new_members, old_members = new.getmembers(), old.getmembers()
            if len(new_members) != len(old_members):
                raise RuntimeError(f"{len(new_members)} members, expected {len(old_members)}")
            for a, b, digest in zip(old_members, new_members, digests, strict=True):
                gz = a.isfile() and a.name.endswith(PLAIN)
                if b.name != (a.name + ".gz" if gz else a.name):
                    raise RuntimeError(f"member {b.name!r} where {a.name!r} was")
                if not a.isfile():
                    continue
                f = new.extractfile(b)
                assert f is not None
                payload = gzip.decompress(f.read()) if gz else f.read()
                if hashlib.sha256(payload).hexdigest() != digest or len(payload) != a.size:
                    raise RuntimeError(f"{b.name}: payload differs from the original")
                if not gz and _header(old_raw, a) != _header(new_raw, b):
                    raise RuntimeError(f"{b.name}: header differs from the original")

        # 3. swap it in, unless the original changed under us
        now = os.stat(path)
        if (now.st_ino, now.st_size, now.st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns):
            raise RuntimeError("the original changed while it was being compressed")
        os.chmod(tmp, st.st_mode & 0o7777)
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(tmp, path)
        dfd = os.open(os.path.dirname(path), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        out.update(
            status="compressed",
            n_physics=n_plain,
            bytes_after=os.stat(path).st_size,
            sha256_members=hashlib.sha256("".join(d or "-" for d in digests).encode()).hexdigest(),
        )
    except Exception as e:  # noqa: BLE001 - logged per tar; the original is untouched
        if os.path.exists(tmp):
            os.unlink(tmp)
        out.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        out["seconds"] = round(time.time() - t0, 1)
    return out


def run(args) -> int:
    tars = Path(args.list).read_text().split()[args.task :: args.tasks]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"task_{args.task:03d}.jsonl"
    errors = 0
    with open(log, "a") as f, mp.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(compress_any, tars, chunksize=8), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            errors += res["status"] == "error"
            if res["status"] == "error" or i % 1000 == 0 or res.get("tar"):
                print(
                    f"[{i}/{len(tars)}] {res['status']} {res.get('tar') or res['file']}", flush=True
                )
    print(f"task {args.task}: {len(tars)} entries, {errors} errors -> {log}")
    return 1 if errors else 0


def check(args) -> int:
    tars = Path(args.list).read_text().split()
    last = {}
    for log in sorted(Path(args.log_dir).glob("task_*.jsonl")):
        for line in log.read_text().splitlines():
            r = json.loads(line)
            key = r.get("tar") or r["file"]
            if key not in last or last[key]["status"] not in WROTE:
                last[key] = r  # a rerun's "done" keeps the line that compressed it
    ok = {t for t, r in last.items() if r["status"] in (*WROTE, "done")}
    missing = [t for t in tars if t not in ok]
    with mp.Pool(args.workers) as pool:
        plain_left = [t for t, n in zip(tars, pool.map(_count_plain, tars)) if n]
    before = sum(r["bytes_before"] for t, r in last.items() if r["status"] in WROTE)
    after = sum(r["bytes_after"] for t, r in last.items() if r["status"] in WROTE)
    print(
        json.dumps(
            {
                "listed": len(tars),
                "logged_ok": len(ok & set(tars)),
                "compressed": sum(r["status"] in WROTE for r in last.values()),
                "already_done": sum(r["status"] == "done" for r in last.values()),
                "not_ok": missing[:20],
                "n_not_ok": len(missing),
                "plain_left": plain_left[:20],
                "n_plain_left": len(plain_left),
                "bytes_before_compressed": before,
                "bytes_after_compressed": after,
            },
            indent=1,
        )
    )
    return 0 if not missing and not plain_left else 1


def _count_plain(path: str) -> int:
    """Plain `.physics` members left in a tar; 1 for a loose file still plain (or lost)."""
    if not path.endswith(".tar"):
        return int(os.path.exists(path) or not os.path.exists(path + ".gz"))
    with tarfile.open(path, "r:") as t:
        return sum(m.isfile() and m.name.endswith(PLAIN) for m in t.getmembers())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list")
    pl.add_argument("--roots", nargs="+", required=True)
    pl.add_argument("--out", required=True)
    pl.add_argument("--what", choices=("tars", "loose", "both"), default="tars")
    pr = sub.add_parser("run")
    pr.add_argument("--list", required=True)
    pr.add_argument("--log-dir", required=True)
    pr.add_argument("--task", type=int, default=0)
    pr.add_argument("--tasks", type=int, default=1)
    pr.add_argument("--workers", type=int, default=16)
    pc = sub.add_parser("check")
    pc.add_argument("--list", required=True)
    pc.add_argument("--log-dir", required=True)
    pc.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)
    if args.cmd == "list":
        tars = (list_tars(args.roots) if args.what != "loose" else []) + (
            list_loose(args.roots) if args.what != "tars" else []
        )
        Path(args.out).write_text("".join(t + "\n" for t in tars))
        print(f"{len(tars)} entries -> {args.out}")
        return 0
    return run(args) if args.cmd == "run" else check(args)


if __name__ == "__main__":
    sys.exit(main())
