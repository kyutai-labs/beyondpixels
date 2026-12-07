"""Cross-evaluation plumbing: score a checkpoint on another split and write the result to json."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from physical_world_model.eval_jobs import EvalJob

REPO = Path(__file__).resolve().parents[3]


def _job(tmp_path, **config):
    base = {"checkpoint": "/x/checkpoint-7/checkpoint.pth", "wandb_run_name": "cell"}
    train_cfg = OmegaConf.create(
        {"dataset": {"train_webdataset_index": "train.json", "test_webdataset_index": "own.json"}}
    )
    return EvalJob(
        config=SimpleNamespace(**(base | config)),
        train_cfg=train_cfg,
        wm=None,
        settings=SimpleNamespace(is_main_process=True),
        device=torch.device("cpu"),
        train_steps=7,
    )


def test_test_index_defaults_to_the_checkpoints_own_split(tmp_path):
    assert _job(tmp_path, test_index=None).test_index == "own.json"
    assert _job(tmp_path, test_index="away.json").test_index == "away.json"


def test_write_json_records_what_was_scored(tmp_path):
    out = tmp_path / "cell" / "results.json"
    _job(tmp_path, test_index="away.json", output_json=str(out)).write_json({"delta/x": 1.5})
    got = json.loads(out.read_text())
    assert got["test_index"] == "away.json" and got["train_index"] == "train.json"
    assert got["run_name"] == "cell" and got["delta/x"] == 1.5 and got["train_steps"] == 7
    _job(tmp_path, output_json=None).write_json({"delta/x": 1.0})  # no file asked for: no-op


def test_wm_metrics_config_accepts_the_overrides():
    cfg = OmegaConf.load(REPO / "packages/training/config/eval/metrics/wm_metrics.yaml")
    OmegaConf.set_struct(cfg, True)
    cfg.merge_with_dotlist(["test_index=a.json", "output_json=b.json"])
    config = instantiate(cfg)
    assert (config.test_index, config.output_json) == ("a.json", "b.json")
