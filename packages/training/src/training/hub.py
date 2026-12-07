"""The released checkpoints, fetched from the Hugging Face Hub on first use.

The models live in three repos, huggingface.co/kyutai/{SCWM,DSWM,VWM}. Each holds a
`manifest.json` at its root: release key (`transition_tf_delta`, `codec`, `vizdoom/dswm`, ...)
-> the folder or file in the repo, with its sha256. `resolve(key)` downloads that folder into the
Hugging Face cache (HF_HOME) the first time, checks the sha256 once, and returns its local path.

A reference to a released checkpoint is written `hf:<key>[/<file>]`; every loader takes it
through `training.checkpoints.resolve_checkpoint`, so building a sweep downloads nothing and a
job fetches only what it loads. Two older forms resolve the same way when they do not exist on
disk: `checkpoints/<key>` (the saved configs' `${oc.env:CKPT_ROOT,checkpoints}/<key>`) and a path
under $CKPT_ROOT. A missing state-statistics file is looked up in the repos' `stats/` by name.

Environment:

    CKPT_ROOT        a local directory holding the release, one directory per key: used first
                     (a key missing there still comes from the Hub)
    HF_TOKEN         a Hugging Face token (needed while the repos are private)
    HF_HOME          where the cache lives (default ~/.cache/huggingface)
    HF_HUB_OFFLINE   1: read the cache only
    PAPER_HF_REPOS   other repos to read, comma-separated (default: the three above)
    PAPER_HF_REVISION  a branch, tag or commit of the repos to read (default: main)
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

REPOS = ("kyutai/SCWM", "kyutai/DSWM", "kyutai/VWM")
PREFIX = "hf:"
#: What `${oc.env:CKPT_ROOT,checkpoints}` resolves to when CKPT_ROOT is unset.
DEFAULT_ROOT = "checkpoints"
#: The file whose sha256 a directory entry's `sha256` describes.
WEIGHTS = "checkpoint.pth"


def repos() -> tuple[str, ...]:
    env = os.environ.get("PAPER_HF_REPOS")
    return tuple(r.strip() for r in env.split(",") if r.strip()) if env else REPOS


def revision() -> str | None:
    return os.environ.get("PAPER_HF_REVISION") or None


def _hub_error(repo: str, err: Exception) -> Exception:
    token = "HF_TOKEN is set" if os.environ.get("HF_TOKEN") else "HF_TOKEN is unset"
    return RuntimeError(
        f"cannot read {repo} on huggingface.co ({type(err).__name__}: {err}). While the repos "
        f"are private, export HF_TOKEN=<a token with read access> ({token}); offline, set "
        "HF_HUB_OFFLINE=1 to use the cache, or point CKPT_ROOT at a local copy of the release."
    )


def _download(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, filename, revision=revision()))
    except Exception as err:  # noqa: BLE001 - re-raised with what to do about it
        raise _hub_error(repo, err) from err


def _snapshot(repo: str, path: str) -> Path:
    """Download `path` (a file or a folder) of `repo`; the local snapshot root."""
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo, allow_patterns=[path, f"{path}/*", f"{path}/**"], revision=revision()
            )
        )
    except Exception as err:  # noqa: BLE001
        raise _hub_error(repo, err) from err


#: Release keys the code uses for a folder of standalone files, -> that folder in its repo.
FOLDER_ALIASES = {"rl_policies/reach": "rocket_league/rl_policies"}


def _sha(v: Any) -> str | None:
    return v.get("sha256") if isinstance(v, dict) else v


def _entries(m: Any) -> dict[str, dict[str, Any]]:
    """One repo's manifest.json as key -> entry. Its `models` are keyed by their `code_key`
    (the release key, `transition_tf_delta`) and by their own name (`scwm_rl_transition`); its
    standalone `files` (state statistics, RL policies, ball_tracker.pt) by their path in the
    repo, and each folder of them by that folder's path (`vizdoom/rl_policies`, `stats`)."""
    if isinstance(m, list):
        m = {"models": m}
    models = m.get("models", {} if "files" in m else m)
    if isinstance(models, list):
        models = {e["key"]: e for e in models}
    out: dict[str, dict[str, Any]] = {}
    for name, e in models.items():
        for key in dict.fromkeys((e.get("code_key") or name, name)):
            out[key] = e
    folders: dict[str, dict[str, str]] = {}
    for path, e in (m.get("files") or {}).items():
        path = str((e.get("path") if isinstance(e, dict) else None) or path).strip("/")
        out[path] = {**(e if isinstance(e, dict) else {"sha256": e}), "path": path}
        parent = PurePosixPath(path).parent.as_posix()
        if parent != ".":
            folders.setdefault(parent, {})[PurePosixPath(path).name] = _sha(e)
    for folder, hashes in folders.items():
        out.setdefault(folder, {"path": folder, "sha256": hashes})
    for alias, folder in FOLDER_ALIASES.items():
        if folder in out and alias not in out:
            out[alias] = out[folder]
    return out


@functools.cache
def manifest() -> dict[str, dict[str, Any]]:
    """Every repo's manifest.json merged: key -> its entry, plus `repo`."""
    merged: dict[str, dict[str, Any]] = {}
    for repo in repos():
        for key, e in _entries(json.loads(_download(repo, "manifest.json").read_text())).items():
            if key in merged:
                raise ValueError(f"key {key!r} is in both {merged[key]['repo']} and {repo}")
            merged[key] = {**e, "repo": repo}
    return merged


def entry(key: str) -> dict[str, Any]:
    key = key.strip("/")
    entries = manifest()
    if key not in entries:
        raise LookupError(
            f"{key!r} is not a released checkpoint; the releases ({', '.join(repos())}) hold: "
            + ", ".join(sorted(entries))
        )
    return entries[key]


def _repo_path(e: dict[str, Any]) -> str:
    return str(e.get("path") or e.get("path_in_repo") or e["file"]).strip("/")


def _expected_hashes(e: dict[str, Any], local: Path) -> dict[Path, str]:
    """file -> sha256 the manifest promises for `local` (the entry's file or folder)."""
    files = e.get("files")
    if isinstance(files, dict) and files and local.is_dir():  # every file of the folder
        return {local / name: _sha(v) for name, v in files.items() if _sha(v)}
    sha = e.get("sha256")
    if isinstance(sha, dict):
        return {local / name: h for name, h in sha.items()}
    return {local if local.is_file() else local / WEIGHTS: sha}


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _marker_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / ".paper_sha256_verified"


def verify(key: str, local: Path, e: dict[str, Any]) -> None:
    """Check the sha256 of `local` against the manifest once: a marker named by the hash, holding
    the verified file's real path, skips the check afterwards."""
    from filelock import FileLock

    markers = _marker_dir()
    markers.mkdir(parents=True, exist_ok=True)
    for file, expected in _expected_hashes(e, local).items():
        real = str(file.resolve())
        marker = markers / expected
        if marker.is_file() and marker.read_text() == real:
            continue
        # Every rank of a job resolves the same key: one hashes, the others wait for its marker.
        with FileLock(str(marker) + ".lock"):
            if marker.is_file() and marker.read_text() == real:
                continue
            logger.info(f"checking the sha256 of {key}: {file}")
            got = sha256(file)
            if got != expected:
                raise ValueError(
                    f"{key}: {file} has sha256 {got}, the manifest of {e['repo']} says {expected}; "
                    "delete it from the cache and download it again"
                )
            marker.write_text(real)


def resolve(key: str) -> Path:
    """The local path of the release `key` (its folder, or its file): $CKPT_ROOT/<key> when it
    exists, else downloaded from the Hub (once) and checked against the manifest's sha256."""
    key = key.strip("/")
    root = os.environ.get("CKPT_ROOT")
    if root and (Path(root) / key).exists():
        return Path(root) / key
    e = entry(key)
    path = _repo_path(e)
    local = _snapshot(e["repo"], path) / path
    if not local.exists():
        raise FileNotFoundError(f"{key}: {path} is in the manifest of {e['repo']} but not in it")
    verify(key, local, e)
    return local


def split_key(ref: str) -> tuple[str, str]:
    """`key/rest` -> (the longest released key it starts with, rest)."""
    parts = PurePosixPath(ref.strip("/")).parts
    entries = manifest()
    for n in range(len(parts), 0, -1):
        key = "/".join(parts[:n])
        if key in entries:
            return key, "/".join(parts[n:])
    entry("/".join(parts))  # raises the LookupError listing the keys
    raise AssertionError


def resolve_ref(ref: str) -> Path:
    """`hf:<key>[/<file>]` (or `<key>[/<file>]`) -> its local path."""
    ref = ref.removeprefix(PREFIX).strip("/")
    root = os.environ.get("CKPT_ROOT")
    if root and (Path(root) / ref).exists():
        return Path(root) / ref
    key, rest = split_key(ref)
    local = resolve(key)
    return local / rest if rest else local


def release_ref(path: str | Path) -> str | None:
    """The release reference a path stands for, or None: `hf:<ref>` itself, or a path under
    `checkpoints/` (relative) or $CKPT_ROOT that does not exist on disk."""
    s = str(path)
    if s.startswith(PREFIX):
        return s
    p = Path(s)
    if p.exists():
        return None
    for root in (os.environ.get("CKPT_ROOT"), DEFAULT_ROOT):
        if not root:
            continue
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if rel.parts:
            return PREFIX + rel.as_posix()
    return None


def resolve_path(path: str | Path) -> Path:
    """`path` itself when it exists, else the release file it names: an `hf:` reference, a
    missing `checkpoints/<key>` or `$CKPT_ROOT/<key>`, or a missing state-statistics file
    (`*.safetensors`) shipped in the repos' `stats/` under the same name."""
    ref = release_ref(path)
    if ref is not None:
        return resolve_ref(ref)
    p = Path(path)
    if p.exists() or p.suffix != ".safetensors":
        return p
    stats = [k for k, e in manifest().items() if PurePosixPath(_repo_path(e)).name == p.name]
    if len(stats) != 1:
        return p
    logger.info(f"{p} does not exist: using the released {stats[0]}")
    return resolve(stats[0])


def main(argv: list[str] | None = None) -> None:
    """`python -m training.hub <key>... | --all`: download (and check) released checkpoints
    ahead of the jobs that load them; prints key -> local path."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("keys", nargs="*", help="release keys (`python -m training.hub --list`)")
    parser.add_argument("--all", action="store_true", help="every released key")
    parser.add_argument("--list", action="store_true", help="list the keys and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.list:
        for key, e in sorted(manifest().items()):
            print(f"{key}\t{e['repo']}/{_repo_path(e)}")
        return
    keys = args.keys
    if args.all:  # one key per model or file, not its aliases nor its folder
        seen: dict[tuple[str, str], str] = {}
        for key, e in sorted(manifest().items()):
            if isinstance(e.get("sha256"), str):
                seen.setdefault((e["repo"], _repo_path(e)), e.get("code_key") or key)
        keys = sorted(seen.values())
    for key in keys:
        print(f"{key}\t{resolve(key)}")


if __name__ == "__main__":
    main()
