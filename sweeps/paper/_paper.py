"""Shared paths and grid builders for the sweeps that reproduce the paper.

Every path is read here, from the environment:

    DATA_ROOT    datasets: the Rocket Science corpus, its latents, the RoLeSynth data (default: data/)
    CKPT_ROOT    optional: a local copy of the released checkpoints, one directory per key of
                 PAPER_CHECKPOINTS. Unset (the default), they download from
                 huggingface.co/kyutai/{SCWM,DSWM,VWM} on first use (training.hub; HF_TOKEN, HF_HOME)
    LOG_ROOT     where new runs land, <LOG_ROOT>/<sweep file name>/<run hash>/ (default: runs/)
    PARTITION    the Slurm partition every job is submitted to (default: gpu)
    PAPER_CKPTS  `paper` (default) scores the released checkpoints; `retrained` scores the runs
                 the training sweeps here produce
    PAPER_CODEC, PAPER_TRAIN_LATENTS   another codec and its precomputed latents

Launch a sweep with launcheon's CLI from the repo root (`cmd` prints, `submit` submits):

    cd <repo> && uv run python sweeps/paper/t2_transition.py cmd

A run's directory is a hash of its name, which holds the arm's flags: change a flag and the run
gets a new directory; to rerun an arm unchanged into a fresh one, rename it.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from training.exp_management import build_grid

REPO = Path(__file__).resolve().parents[2]

DATA_ROOT = os.environ.get("DATA_ROOT", f"{REPO}/data")
#: A local copy of the release, read before the Hub (training.hub.resolve); None: the Hub only.
CKPT_ROOT = os.environ.get("CKPT_ROOT")
LOG_ROOT = os.environ.get("LOG_ROOT", f"{REPO}/runs")
PARTITION = os.environ.get("PARTITION", "gpu")
CKPT_SOURCE = os.environ.get("PAPER_CKPTS", "paper")
assert CKPT_SOURCE in ("paper", "retrained"), f"PAPER_CKPTS={CKPT_SOURCE!r}"

# --- Data: the Rocket Science corpus -----------------------------------------------------------
DATASETS = DATA_ROOT
DATASET = "role_multi_260605_576p_20fps"
TRAIN_LATENTS = os.environ.get("PAPER_TRAIN_LATENTS", f"{DATASETS}/{DATASET}_latents_train")
CORPUS_TRAIN = f"{DATASETS}/{DATASET}_physics_train_label_v4/index.json"
CORPUS_TEST = f"{DATASETS}/{DATASET}_physics_test_label_v4/index.json"
STATS_10FPS = f"{DATASETS}/role_multi_physics_merged/physical_state_stats_v8_10fps.safetensors"
STATS_DSWM = f"{DATASETS}/role_multi_physics_merged/physical_state_stats_v7.safetensors"
#: RoLeSynth trajectories and training mixes (rolesynth_data.py).
ROLESYNTH = f"{DATASETS}/rolesynth"

#: Loader settings shared by every model trained on the precomputed latents.
LATENT_LOADER = {
    "dataloader.clips_per_recording": 32,
    "dataloader.shuffle_buffer_size": 128,
    "dataloader.num_workers": 8,
    "dataloader.prefetch_factor": 4,
}


def release(key: str) -> str:
    """The reference to the released checkpoint `key`, `hf:<key>`: every loader resolves it
    (training.checkpoints.resolve_checkpoint) to $CKPT_ROOT/<key> when that exists, else to its
    download from the Hugging Face Hub, so building a sweep fetches nothing."""
    return f"hf:{key}"


# --- The frozen DINOv3 codec every video model shares (s0_codec.py) ---------------------------
CODEC = os.environ.get("PAPER_CODEC", release("codec"))

# --- The checkpoints behind the reported numbers -----------------------------------------------
# Table 1's SCWM and DSWM are the runs of t2_*.py / t3_dswm.py; its VWM row pools the three runs
# of vwm_seeds.py, of which one (seed 91011, "C", the lowest gFID) is released. In paper mode the
# key `vwm` (the single VWM of Table 8 and Figure 3) resolves to that released run.
#: Released checkpoints: huggingface.co/kyutai/{SCWM,DSWM,VWM} (their manifest.json maps each key
#: to its folder), or one directory each under CKPT_ROOT.
RELEASED = (
    "transition_tf_delta",  # Table 1, SCWM transition model
    "renderer_ego_ball_rope",  # Table 1, SCWM renderer
    "dswm_rel_rope",  # Table 1, DSWM
    "vwm_seed91011",  # Table 1, VWM (run C)
    "dswm_f3_paired_states",  # App. H.3
    "policy_rosc",  # Figure 5 right (fig4_policy_train.py)
    "policy_synth_rosc",
    "policy_synth_zoo",
    "policy_rosc_synth_rosc",
    "policy_rosc_synth_zoo",
    *(
        f"transition_ladder_w{w}" for w in (256, 384, 512, 704, 1024, 1472, 2048, 2304)
    ),  # Fig. 3, App. K
)
PAPER_CHECKPOINTS: dict[str, str] = {key: release(key) for key in RELEASED}
PAPER_CHECKPOINTS["vwm"] = PAPER_CHECKPOINTS["vwm_seed91011"]


#: Where the training sweeps in this folder put each checkpoint: key -> (sweep, arm, step).
RETRAINED: dict[str, tuple[str, str, int]] = {
    "vwm": ("t1_vwm", "vwm_1b", 250_000),
    **{f"vwm_seed{s}": ("vwm_seeds", f"seed{s}", 250_000) for s in (1234, 5678, 91011)},
    **{
        f"renderer_{rope}": ("t2_renderer", arm, 250_000)
        for rope, arm in [
            ("no_rope", "no_rope"),
            ("ego_rope", "ego_rope"),
            ("ego_ball_rope", "ego_ball"),
            ("all_rope", "all_rope"),
        ]
    },
    **{
        f"transition_{arm}": ("t2_transition", arm, 50_000)
        for arm in ("tf_delta", "tf_abs", "df_abs")
    },
    **{f"dswm_{arm}": ("t3_dswm", arm, 250_000) for arm in ("abs", "abs_rope", "rel", "rel_rope")},
    "dswm_f3_paired_states": ("appf3_mixed_v2", "paired_states", 200_000),
    **{
        f"policy_{arm}": ("fig4_policy_train", arm, 100_000)
        for arm in ("rosc", "synth_rosc", "synth_zoo", "rosc_synth_rosc", "rosc_synth_zoo")
    },
}


def released(key: str) -> bool:
    """Whether checkpoint(key) resolves: always under PAPER_CKPTS=retrained."""
    return CKPT_SOURCE == "retrained" or key in PAPER_CHECKPOINTS


def checkpoint(key: str, retrained: str | None = None) -> str:
    """The checkpoint for `key`: the released one, or under PAPER_CKPTS=retrained the one the
    training sweep in RETRAINED writes (`retrained` overrides that path). The training sweep
    is imported only then, so the default never builds its grid."""
    if CKPT_SOURCE == "paper":
        if key not in PAPER_CHECKPOINTS:
            sweep = RETRAINED.get(key, ("fig3_transition_ladder",))[0]
            raise LookupError(
                f"checkpoint {key!r} is not released: train it with sweeps/paper/{sweep}.py "
                "and set PAPER_CKPTS=retrained"
            )
        return PAPER_CHECKPOINTS[key]
    if retrained is not None:
        return retrained
    sweep, arm, step = RETRAINED[key]
    return trained(sweep, step, arm=arm)


def parent(key: str) -> str:
    """A fine-tune's parent: checkpoint(key) when it is released, else the run of the training
    sweep in RETRAINED (which the user trains first), so an unreleased parent never fails a build."""
    if released(key):
        return checkpoint(key)
    sweep, arm, step = RETRAINED[key]
    return trained(sweep, step, arm=arm)


def trained(sweep: str, step: int, **arm: Any) -> str:
    """The step-`step` checkpoint of the run of sweeps/paper/<sweep>.py whose swept values
    match `arm`."""
    return f"{run_dir(importlib.import_module(sweep).EXPERIMENT_GRID, **arm)}/checkpoint-{step}"


def appf3_checkpoints(step: int = 200_000) -> dict[str, str]:
    """The App. H.3 DSWMs to score, name -> checkpoint dir: the released `paired_states` model,
    or under PAPER_CKPTS=retrained every appf3_mixed_v2*.py run with a checkpoint at `step`."""
    if CKPT_SOURCE == "paper":
        return {"paired_states": PAPER_CHECKPOINTS["dswm_f3_paired_states"]}
    found = {}
    for sweep in ("appf3_mixed_v2", "appf3_mixed_v2_control"):
        for meta in sorted(Path(f"{LOG_ROOT}/{sweep}").glob("*/.launcheon.json")):
            name = json.loads(meta.read_text())["cli_flags"]["kwargs"]["wandb.name"].split("-")[-1]
            ckpt = meta.parent / f"checkpoint-{step}"
            if ckpt.exists():
                found[name] = str(ckpt)
    if not found:
        raise LookupError(f"no appf3_mixed_v2*.py run under {LOG_ROOT} has checkpoint-{step}")
    return found


def experiment(grid: Any, **arm: Any) -> Any:
    """The one experiment in `grid` whose swept values match `arm`, e.g. arm="ego_ball"."""
    matches = [
        exp
        for exp in grid
        if all(str(exp.get_value_from_anyquery(k)) == str(v) for k, v in arm.items())
    ]
    assert len(matches) == 1, f"{len(matches)} experiments match {arm}"
    return matches[0]


def run_dir(grid: Any, **arm: Any) -> str:
    """The log dir of `experiment(grid, **arm)`. A run trained before its sweep's flags
    changed sits under the old hash; it is then found next to it by its W&B name (unique per
    arm), so an eval of an already-trained run does not need the training flags frozen."""
    exp = experiment(grid, **arm)
    log_dir = Path(exp.log_dir)
    if log_dir.exists():
        return str(log_dir)
    name = str(exp.get_value_from_anyquery("wandb.name"))
    for meta in sorted(log_dir.parent.glob("*/.launcheon.json")):
        if json.loads(meta.read_text())["cli_flags"]["kwargs"].get("wandb.name") == name:
            return str(meta.parent)
    return str(log_dir)


def load_sweep(path: Path) -> Any:
    """The module of the sweep file at `path`, with this folder importable."""
    sys.path.insert(0, str(Path(__file__).parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Recipes shared by several sweeps -------------------------------------------------------
CFG = "model.architecture.config"

#: The sampling seeds every Tables 1-3 number is scored at (global batch b of the clip list samples
#: under neural_renderer.metrics.batch_seed(seed, b), whatever the world size), so it
#: can be reported as mean +- spread: sampling noise alone moves gFID by ~0.01.
EVAL_SEEDS = [0, 1, 2]


def transition_schedule(steps: int, batch: int) -> dict[str, Any]:
    """Table 1's transition-model schedule: the lr follows the batch by its square root from
    1e-4 at 128; a 1 % warmup, then constant, then a linear decay over the last 20 %; the batch
    ramps up over the first 10 %."""
    return {
        "run.batch_size": batch,
        "run.steps": steps + 1,
        "run.batch_rampup_steps": steps // 10,
        "optim.optimizer.lr": float(f"{1e-4 * math.sqrt(batch / 128):.3e}"),
        "optim.optimizer.betas": "[0.9,0.95]",
        "optim.scheduler.warmup_steps": steps // 100,
        "optim.scheduler.constant_steps": steps - steps // 100 - steps // 5,
        "optim.scheduler.decay_steps": steps // 5 + 1,
    }


def recipe(parent: dict[str, Any]) -> dict[str, Any]:
    """A training sweep's architecture, data plumbing and metrics, which a fine-tune of its
    runs must keep verbatim: finetune_from loads weights only, and the config saved next to
    the new checkpoints has to describe the same model."""
    return {
        k: v
        for k, v in parent.items()
        if k.startswith(("dataset", "model.", "metrics.")) or k == "optim.name"
    }


SELF_FORCING_STEPS = 20_000


def self_forcing(parent: dict[str, Any], batch: int, parent_lr: float) -> dict[str, Any]:
    """The k-step unroll fine-tune's schedule on top of `parent`'s recipe (t5_self_forcing.py):
    20k steps, a 200-step warmup, then a constant lr at 0.3x the parent's peak scaled by
    sqrt(batch / the parent's batch), and no torch.compile (the unroll's single-frame calls
    would recompile every step)."""
    steps = SELF_FORCING_STEPS
    lr = 0.3 * parent_lr * math.sqrt(batch / parent["run.batch_size"])
    return {
        "run.unroll_weight": 1.0,
        "run.unroll_grad": "all",
        "run.compile": False,
        "run.batch_size": batch,
        "run.steps": steps + 1,
        "run.checkpoint_keep_permanent_every": "50%",
        "optim.optimizer.lr": float(f"{lr:.3e}"),
        "optim.optimizer.betas": parent["optim.optimizer.betas"],
        "optim.scheduler.warmup_steps": 200,
        "optim.scheduler.constant_steps": steps,
        "optim.scheduler.decay_steps": 0,
    }


def context_self_forcing(
    parent: dict[str, Any],
    parent_lr: float,
    steps: int,
    prob: float = 0.5,
    train_steps: int = 10_000,
    **sf: Any,
) -> dict[str, Any]:
    """Self-forcing, mode `context` (training.self_forcing: the DSWM and the VWM), as a
    fine-tune of `parent`'s recipe: `steps` frames of each window's history are the model's own
    rollout, on `prob` of each batch. The schedule is `self_forcing`'s (a 200-step warmup, a
    constant lr at 0.3x the parent's peak) over `train_steps` (10k: a step costs ~4x the
    parent's, the rollout being serial single-frame denoising), at the parent's batch, so no lr
    scaling;
    torch.compile stays as the parent had it (the rollout's streaming calls compile with dynamic
    shapes, unlike the PWM's trained-through unroll). `sf` passes other run.self_forcing fields
    (sampler_steps, noise_level, ...)."""
    n = train_steps
    return {
        "run.self_forcing.mode": "context",
        "run.self_forcing.steps": steps,
        "run.self_forcing.prob": prob,
        **{f"run.self_forcing.{k}": v for k, v in sf.items()},
        "run.steps": n + 1,
        "run.checkpoint_keep_permanent_every": "50%",
        "optim.optimizer.lr": float(f"{0.3 * parent_lr:.3e}"),
        "optim.optimizer.betas": parent.get("optim.optimizer.betas", "[0.9,0.99]"),
        "optim.scheduler.warmup_steps": 200,
        "optim.scheduler.constant_steps": n,
        "optim.scheduler.decay_steps": 0,
    }


# --- Commands --------------------------------------------------------------------------------
# ffmpeg comes from the pixi env; torch and the packages from uv's. Nothing is installed at
# submit time, which is what lets a job start on a node with no network access to GitHub.
_ENV = "pixi run --frozen uv run --no-sync --frozen"
#: Memory per GPU job (SLURM_MEM, e.g. 1760G for a whole 8-GPU node). W&B follows the environment:
#: WANDB_MODE (default offline), WANDB_ENTITY, WANDB_API_KEY are passed to the jobs as set.
SLURM_MEM = os.environ.get("SLURM_MEM", "1760G")
_HEADER = (
    f"#SBATCH --mem={SLURM_MEM}\n"
    'export WANDB_MODE="${WANDB_MODE:-offline}"\n'
    'export TRITON_CACHE_DIR="/tmp/triton_cache_dir_$USER/"'
)


def torchrun(script: str) -> str:
    """A command running `script` on every GPU of the job. On a multi-node grid launcheon
    rewrites the torchrun call itself (--nnodes, rendezvous on the first node)."""
    return f"{_ENV} torchrun --nproc_per_node=8 --log-dir {{{{launcheon.exp.log_dir}}}}/torchrun_logs {script}"


def python(script: str) -> str:
    """A command running `script` once (it parallelises itself, or is CPU-bound)."""
    return f"{_ENV} python {script}"


def cpu(cpus: int, hours: int, mem_gb: int | None = None) -> dict[str, Any]:
    """grid() arguments for a CPU-only job; `mem_gb` defaults to 240 GB per 28 CPUs."""
    mem_gb = mem_gb or round(cpus * 240 / 28)
    return {
        "num_gpus": 0,
        "num_cpus_per_gpu": cpus,
        "slurm_header": f"#SBATCH --time={hours}:00:00\n#SBATCH --mem={mem_gb}G",
    }


def stage(variable: str, grids: dict[str, Any]) -> Any:
    """The grid of the stage the environment variable `variable` names (default: the first),
    for sweeps whose stages run one after the other."""
    name = os.environ.get(variable, next(iter(grids)))
    assert name in grids, f"{variable}={name!r}, not one of {list(grids)}"
    return grids[name]


def grid(
    file: str,
    base_cmd: str,
    sweep: dict[str, Any],
    *,
    num_nodes: int = 1,
    num_gpus: int = 8,
    nicknames: dict[str, str] | None = None,
    argparse: bool = False,
    log_dir: str | None = None,
    **kwargs: Any,
):
    """The launcheon grid for one paper sweep, logging under LOG_ROOT/<sweep file name> (or
    `log_dir`).

    Training scripts take hydra `key=value` overrides; `argparse=True` emits `--key value` for
    the eval and analysis scripts instead.
    """
    name = Path(file).stem
    return build_grid(
        base_name=name,
        log_dir=log_dir or f"{LOG_ROOT}/{name}",
        base_cmd=base_cmd,
        num_gpus=num_gpus,
        num_nodes=num_nodes,
        num_cpus_per_gpu=kwargs.pop("num_cpus_per_gpu", 28),
        partition=PARTITION,
        kwargs_nicknames=nicknames,
        parser_format="argparse" if argparse else "hydra",
        slurm_header=kwargs.pop("slurm_header", _HEADER),
        work_dir=REPO.as_posix(),
        git_sync=False,
        git_repo=None,
        git_branch=None,
        git_commit=None,
        locked=False,
        include_common_args_in_name=True,
        **kwargs,
        **sweep,
    )
