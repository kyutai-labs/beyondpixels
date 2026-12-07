"""Launcheon experiment grids with the cluster's defaults, and the eval grids a training run
submits for its checkpoints (`python exp_management.py --ckpt <checkpoint> submit`).

Any method added to `CustomSlurmExperimentGrid` becomes a CLI command of every sweep.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import rich
from hydra.utils import instantiate
from launcheon import Experiment, SlurmExperimentGrid
from omegaconf import OmegaConf
from rich.columns import Columns
from rich.progress_bar import ProgressBar

from training.validation.eval_pipeline import EvalCodecPipeline


def __list_ckpt_epochs__(exp: Experiment) -> list[int]:
    """List all epochs of checkpoints found for a given experiment"""
    steps = []
    if os.path.exists(exp.log_dir):
        for ckpt_dir in os.listdir(exp.log_dir):
            if ckpt_dir.startswith("checkpoint-") and os.path.exists(
                os.path.join(exp.log_dir, ckpt_dir, "checkpoint.pth")
            ):
                steps.append(int(ckpt_dir[len("checkpoint-") :]))
    return sorted(steps)


class EvalExperimentGrid:
    """One object to store all evaluation experiment grids together"""

    def __init__(self, eval_grids: list[tuple[str, SlurmExperimentGrid]]):
        self.grids = eval_grids

    @classmethod
    def from_eval_pipeline(
        cls, pipeline: EvalCodecPipeline, checkpoints: list[str] | None = None
    ) -> EvalExperimentGrid:
        grids = []
        if checkpoints is None:
            checkpoints = [pipeline.config.checkpoint]

        for ckpt in checkpoints:
            sig = Path(ckpt).parents[1].name
            train_steps = int(Path(ckpt).parents[0].name.rsplit("-", 1)[1])
            pipeline.wandb_train_steps = train_steps
            # Setup checkpoint and wandb stuff for all subconfig
            pipeline.update_checkpoint(ckpt)
            for name, subconfig in pipeline.subconfigs:
                subconfig.wandb_run_name = f"step-{train_steps}_{name}"
                sweep = {k: v for k, v in subconfig if v is not None}
                sweep["output_dir"] = "{{launcheon.exp.log_dir}}"
                grids.append(
                    (
                        name,
                        build_grid(
                            base_cmd=subconfig._cmd,
                            slurm_header=(
                                "unset CUDA_VISIBLE_DEVICES\n"
                                "unset $(env | grep -i '^WANDB' | cut -d= -f1)\n"
                                "unset $(env | grep -i '^SLURM' | cut -d= -f1)\n"
                                'export TRITON_CACHE_DIR="/tmp/triton_cache_dir_$USER/"'
                            ),
                            base_name=f"eval_{sig}",
                            log_dir=subconfig.output_dir,
                            skip_sanity_checks=True,
                            # Gives nicer name in that case
                            include_common_args_in_name=False,
                            **sweep,
                        ),
                    )
                )
        return EvalExperimentGrid(grids)

    @classmethod
    def from_eval_pipeline_config(
        cls, config_path: str, checkpoints: list[str] | None = None
    ) -> EvalExperimentGrid:
        cfg = OmegaConf.load(config_path)
        eval_pipeline = EvalCodecPipeline(instantiate(cfg["eval"]).eval_pipeline)
        return EvalExperimentGrid.from_eval_pipeline(eval_pipeline, checkpoints=checkpoints)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | list[str]) -> EvalExperimentGrid:
        # checkpoint path
        if isinstance(checkpoint_path, str):
            checkpoint_path = [checkpoint_path]

        if len(checkpoint_path) == 0:
            rich.print("[yellow]WARN:[/]Did not find any checkpoints to evaluate")
            sys.exit(0)

        for ckpt in checkpoint_path:
            assert (ckpt.endswith(".pth") or ckpt.endswith(".pt")) and os.path.exists(ckpt), (
                f"Invalid checkpoint {ckpt=}"
            )

        base_dir = Path(ckpt).parents[1]
        config_path = [x for x in base_dir.iterdir() if x.name.endswith("_config.yaml")]
        assert len(config_path) == 1, f"Found != 1 config on path {base_dir}, {config_path=}"
        return EvalExperimentGrid.from_eval_pipeline_config(
            config_path[0], checkpoints=checkpoint_path
        )

    def submit(self, *args: Any, **kwargs: Any):
        for _, grid in self.grids:
            grid.submit(*args, **kwargs)

    def status(self, *args: Any, **kwargs: Any):
        for _, grid in self.grids:
            grid.status(*args, **kwargs)

    def log(self, *args: Any, **kwargs: Any):
        for _, grid in self.grids:
            grid.log(*args, **kwargs)

    def jobids(self, *args: Any, **kwargs: Any):
        ids = []
        for _, grid in self.grids:
            for exp in grid:
                ids.append(exp.jobid)
        print("\n".join(str(x) for x in ids))

    def print(self, *args: Any, **kwargs: Any):
        for name, grid in self.grids:
            rich.print(f"\n[slate_blue1]Evaluation {name}[/]")
            grid.print(*args, **kwargs)

    def cancel(self, *args: Any, **kwargs: Any):
        for _, grid in self.grids:
            grid.cancel(*args, **kwargs)

    def remove(self, *args: Any, **kwargs: Any):
        for _, grid in self.grids:
            grid.remove(*args, **kwargs)

    def table(self, *args: Any, show_fixed: bool = False, **kwargs: Any):
        for name, grid in self.grids:
            rich.print(f"\n[slate_blue1]Evaluation {name}[/]")
            grid.table(*args, show_fixed=show_fixed, **kwargs)


class CustomSlurmExperimentGrid(SlurmExperimentGrid):
    """Subclass experiment grid to easily add new commands useful for this specific codebase"""

    def ckpt(self):
        """Print all available checkpoints"""
        all_ckpts: dict[int, list[int]] = {}
        max_val = 0
        for exp in self:
            steps = __list_ckpt_epochs__(exp)
            if len(steps) > 0:
                all_ckpts[exp.idx] = steps

        if len(all_ckpts) == 0:
            rich.print("[bold yellow]WARN:[/bold yellow] No checkpoints found")
        else:
            max_val = max(x[-1] for x in all_ckpts.values())
            for exp in self:
                if exp.idx in all_ckpts:
                    exp.print_as_header()
                    d = ProgressBar(
                        total=100,
                        completed=100 * all_ckpts[exp.idx][-1] / max_val,
                        width=50,
                    )
                    rich.print(Columns([d, f"step: {all_ckpts[exp.idx][-1]}"]))
                    rich.print(
                        f"[bright_black]available: {all_ckpts[exp.idx]}[/bright_black]",
                    )
            print()

    def clean_ckpt(self, brute: bool = False, keep_latest: bool = True):
        """Cleanup all checkpoint dirs except for the latest"""
        for exp in self:
            steps = sorted(__list_ckpt_epochs__(exp))
            if keep_latest:
                steps = steps[:-1]
            for s in steps:
                ckpt_dir = Path(exp.log_dir) / f"checkpoint-{s}"
                if not ckpt_dir.exists():
                    continue
                if brute:
                    resp = "y"
                else:
                    rich.print(f"Delete [yellow]{ckpt_dir}[/yellow] ? ", end="")
                    resp = input("[y/N]")

                if resp in {"y", "Y", "yes"}:
                    shutil.rmtree(ckpt_dir)
                    rich.print(f"[cyan]Deleted checkpoint dir {ckpt_dir} [/cyan]")

    def clean_opt(self, brute: bool = False, keep_latest: bool = True):
        """Cleanup all training states (optimizer, EMA, ...) except for the latest"""
        for exp in self:
            steps = sorted(__list_ckpt_epochs__(exp))
            if keep_latest:
                steps = steps[:-1]
            for s in steps:
                opt_path = Path(exp.log_dir) / f"checkpoint-{s}" / "training_state.pth"
                if not opt_path.exists():
                    continue
                if brute:
                    resp = "y"
                else:
                    rich.print(f"Delete [yellow]{opt_path}[/yellow] ? ", end="")
                    resp = input("[y/N]")

                if resp in {"y", "Y", "yes"}:
                    opt_path.unlink()
                    rich.print(f"[cyan]Deleted training state {opt_path} [/cyan]")

    def clean_wandb(self, brute: bool = False, keep_latest: bool = True):
        """Remove all wandb logs for the experiments in this sweep. Thread carefully :)"""
        if not self.locked:
            import wandb

            api = wandb.Api()

            for exp in self:
                wandb_entity = exp.get_value_from_anyquery("wandb.entity")
                wandb_project = exp.get_value_from_anyquery("wandb.project")
                wandb_name = exp.get_value_from_anyquery("wandb.name")
                if wandb_name is None or wandb_project is None:
                    continue
                try:
                    runs = list(
                        api.runs(
                            wandb_project
                            if wandb_entity is None
                            else f"{wandb_entity}/{wandb_project}",
                            filters={"display_name": wandb_name},
                            order="-heartbeat_at",
                        )
                    )
                    if keep_latest:
                        runs = runs[1:]

                    for run in runs:
                        rich.print(
                            f"Found existing run [yellow]{wandb_project}/{wandb_name}[/yellow] [ID: {run.id}]"
                        )
                        if brute:
                            resp = "y"
                        else:
                            resp = input("Confirm ? [y/N]")

                        if resp in {"y", "Y", "yes"}:
                            run.delete()
                            rich.print(f"[cyan]Deleted run {run.id}[/cyan]")
                except Exception:  # skip if project does not exist
                    pass

    def _get_eval_grid(self, epoch: int | None = None, all_ckpts: bool = False):
        """The eval grid of each experiment's latest checkpoint, of the one at `epoch`, or of
        every checkpoint (`all_ckpts`)."""
        ckpts: dict[int, list[int]] = {}
        for exp in self:
            steps = __list_ckpt_epochs__(exp)
            if len(steps) > 0:
                ckpts[exp.idx] = steps
        if all_ckpts:
            selected = ckpts
        elif epoch is not None:
            selected = {k: [epoch] for k, v in ckpts.items() if epoch in v}
        else:
            selected = {k: [max(v)] for k, v in ckpts.items()}

        checkpoints = [
            (
                Path(self._exps_dict[idx].log_dir) / f"checkpoint-{step}" / "checkpoint.pth"
            ).as_posix()
            for idx, steps in selected.items()
            for step in steps
        ]
        return EvalExperimentGrid.from_checkpoint(checkpoints)

    def eval(self):
        """Gives direct access to all submethods of the eval-grid from the CLI for the latest eval"""
        return self._get_eval_grid()

    def eval_at(self, steps: int = None):
        """Gives direct access to all submethods of the eval-grid from
        the CLI for the eval at training steps `steps`"""
        return self._get_eval_grid(epoch=steps)

    def eval_all(self):
        """Gives direct access to all submethods of the eval-grid from the CLI for *ALL* the evals ran so far"""
        return self._get_eval_grid(all_ckpts=True)

    def cancel(self):
        """Override cancel to also cancel all associated eval jobs"""
        super().cancel()
        self.eval_all().cancel()


def build_grid(
    # The grid's log directory; each experiment's lands in a hash-named subdirectory.
    log_dir: str,
    # SLURM resources
    num_gpus: int = 8,
    num_nodes: int = 1,
    num_cpus_per_gpu: int = 16,
    partition: str = os.environ.get("PARTITION", "gpu"),
    container_image: str | None = None,
    container_mounts: str | None = None,
    work_dir: str = Path(__file__).parents[4].resolve().as_posix(),
    kwargs_nicknames: dict[str, str] | None = None,
    **kwargs: Any,
) -> SlurmExperimentGrid:
    """A launcheon grid over `kwargs` (the sweep), with the cluster's defaults."""
    # Training scripts take hydra overrides, which is why that is the default, but the eval and
    # video-generation scripts are argparse; let a sweep say so instead of forcing `key=value`
    # onto a script that wants `--key value`.
    parser_format = kwargs.pop("parser_format", "hydra")
    # A sweep can supply its own grid class.
    constructor = kwargs.pop("_constructor", CustomSlurmExperimentGrid)

    return constructor(
        log_dir=log_dir,
        use_hash_in_dirnames=True,
        num_nodes=num_nodes,
        num_gpus=num_gpus,
        num_cpus_per_gpu=num_cpus_per_gpu,
        kwargs_nicknames=kwargs_nicknames,
        parser_format=parser_format,
        partition=partition,
        work_dir=work_dir,
        container_image=container_image,
        container_mounts=container_mounts,
        # To avoid too many replicata of the code, we clone the code *once* per experiment
        # grid (set in `log_dir`/code) then we run the command(s) in git_setup to setup everything
        git_setup=get_git_setup_cmd(),
        # The sweep
        **kwargs,
    )


def get_git_setup_cmd():
    pixi_user = shutil.which("pixi") is not None

    cmd_start, cmd_end = "uv lock;", " uv sync --all-packages --link-mode symlink --quiet"
    cmd_pixi = " pixi install;" if pixi_user else ""
    git_cmd = cmd_start + cmd_pixi + cmd_end

    return git_cmd


def launch_eval_grid(ckpt: str) -> EvalExperimentGrid:
    return EvalExperimentGrid.from_checkpoint(ckpt)


if __name__ == "__main__":
    import fire

    fire.Fire(launch_eval_grid)  # Gives CLI access to the EvalExperimentGrid
