"""scripts/bench/bench_efficiency.py on CPU with tiny models: each stack's stepper runs the
serving loop at steady state (constant cache shapes, so a compiled step never recompiles),
the batch sweep writes the rows the figures read, and scripts/figures/latency.py reads them."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "bench_efficiency", REPO / "scripts" / "bench" / "bench_efficiency.py"
)
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench_efficiency"] = bench
_spec.loader.exec_module(bench)

CPU = torch.device("cpu")


def args(**overrides) -> argparse.Namespace:
    defaults = {
        "warmup": 1, "iters": 2, "large_batch": 16, "max_batch": 4, "max_ms": 1e9,
        "oom_fraction": 0.92, "batch_one_only": False, "video_frames_per_latent": 2,
        "decoder_context": 3,
    }  # fmt: skip
    return argparse.Namespace(**(defaults | overrides))


def test_pwm_step_keeps_a_full_constant_cache():
    model = bench.load_pwm("width:32", CPU)
    assert model.config.teacher_forced and model.config.flow_target == "delta"
    step = bench.pwm_stepper(model, rows=3, device=CPU)
    shapes = set()
    original = model.trunk

    def spy(*a, **kw):
        out = original(*a, **kw)
        if kw.get("kv_caches") is not None:
            shapes.add(tuple(kw["kv_caches"][0][0].shape))
        return out

    model.trunk = spy
    with torch.no_grad():
        for _ in range(3):
            step()
    assert shapes == {(3, model.config.context_length * 4, model.config.n_kv_heads, 32 // 8)}


def test_batch_sweep_rows_and_per_player_cost():
    model = bench.load_pwm("width:32", CPU)
    rows, stopped = bench.batch_sweep(
        lambda b: {"transition": bench.pwm_stepper(model, b, CPU)}, lambda b: 4 * b, args(), CPU
    )
    assert [r["batch"] for r in rows] == [1, 2, 4] and stopped == "max batch 4"
    for row in rows:
        assert row["players"] == 4 * row["batch"]
        assert row["ms_per_latent_frame_per_player"] * row["players"] == row["ms_per_latent_frame"]
        assert row["ms_per_video_frame"] * 2 == row["ms_per_latent_frame"]


def test_renderer_steppers_stream_and_decode_a_window():
    sys.path.insert(0, str(REPO / "packages" / "neural_renderer" / "tests"))
    from test_video_model import tiny_backbone

    from neural_renderer.video_model import VideoNeuralRenderer

    backbone = tiny_backbone(temporal_downsampling=2, attention_context=4)
    decoded: list[int] = []

    class FakeCodec:
        def decode(self, z):
            decoded.append(z.shape[1])
            return z.new_zeros(z.shape[0], z.shape[1] * 2, 3, 4, 4)

    renderer = VideoNeuralRenderer.__new__(VideoNeuralRenderer)
    nn.Module.__init__(renderer)
    renderer.config, renderer.backbone, renderer.codec = backbone.config, backbone, FakeCodec()
    renderer.latent_mean, renderer.latent_std = torch.tensor(0.0), torch.tensor(1.0)
    render, decode = bench.renderer_steppers(renderer, 2, n_frames=4, decoder_context=3, device=CPU)
    with torch.no_grad():
        for _ in range(4):
            render()
            decode()
    assert decoded == [3, 3, 3, 3]


def tiny_vwm(monkeypatch):
    import world_model.latent_world_model as lwm
    from data.actions import ActionConfig
    from ml_utils.utils import ImageConfig
    from world_model.latent_world_model import LatentWorldModel, LatentWorldModelConfig

    image = ImageConfig(height=64, width=128, timesteps=40)

    class FakeCodec(nn.Module):  # what the world model reads off its codec
        latent_dim, temporal_downsampling, spatial_downsampling = 32, 1, 32
        config = type("C", (), {"encoder": type("E", (), {"video": image.model_copy()})})
        info_from_checkpoint: ClassVar[dict] = {"latent_mean_std": (0.0, 1.0)}

        def decode(self, z):
            return z.new_zeros(z.shape[0], z.shape[1], 3, 4, 4)

    monkeypatch.setattr(
        lwm.VideoCodec, "load_from_checkpoint", classmethod(lambda *a, **k: FakeCodec())
    )
    monkeypatch.setattr(lwm, "resolve_checkpoint", lambda path: path)
    config = LatentWorldModelConfig(
        actions=ActionConfig(valid_keys=["W", "A", "S", "D"]),
        video=image,
        codec_checkpoint="codec.pth",
        hidden_dim=32,
        n_head=2,
        n_layers=2,
        n_context_frames=3,
    )
    return LatentWorldModel(config).eval()


def test_vwm_steppers_slide_the_window(monkeypatch):
    model = tiny_vwm(monkeypatch)
    decoded: list[tuple[int, ...]] = []

    def fake_decode(z):  # record the window the decode is asked for
        decoded.append(tuple(z.shape))
        return z.new_zeros(z.shape[0], z.shape[1] * 2, 3, 4, 4)

    model.codec.decode = fake_decode
    step, decode = bench.vwm_steppers(model, {"n_diffusion_steps": 2}, 2, 2, CPU)
    with torch.no_grad():
        for _ in range(3):
            step()
            decode()
    wm = model.world_model
    assert decoded == [(2, 2, model.latent_dim, wm.latent_height, wm.latent_width)] * 3


def test_pwm_recipe_holds_the_window_in_seconds():
    """--pwm-fps (App F.2): 4 s of context at every rate; 10 fps is Table 1's recipe exactly."""
    assert bench.transition_recipe(10) == bench.TRANSITION_RECIPE
    model = bench.load_pwm("width:32", CPU, fps=60)
    assert (model.config.fps, model.config.clip_length, model.config.context_length) == (
        60,
        240,
        239,
    )


def test_speedup_modes_are_extra_items_with_their_own_names():
    """eager_legacy/graphs add transition-only items; the paper's eager/compile items (and so
    their json names, which fig3.py reads) are unchanged."""
    ns = argparse.Namespace(
        pwm_widths=[32], pwm_checkpoints=[], stacks=["pwm", "scwm", "vwm"],
        renderer_checkpoint="r", vwm_checkpoint="v", vwm_widths=[64], vwm_checkpoints=[],
        compile_modes=["eager", "compile", "eager_legacy", "graphs"],
        decode_modes=["window", "kv_cache"],
    )  # fmt: skip
    names = [bench.item_name(i) for i in bench.work_items(ns)]
    assert len(names) == len(set(names))
    for mode in ("eager", "compile"):
        assert f"pwm_w32_{mode}" in names and f"scwm_w32_{mode}" in names
        assert f"vwm_w64_{mode}" in names and f"scwm_w32_{mode}_deckv" in names
    for mode in ("eager_legacy", "graphs"):
        assert f"pwm_w32_{mode}" in names and f"scwm_w32_{mode}_deckv" in names
        assert f"vwm_w64_{mode}" not in names


def test_graphs_mode_step_runs_compiled_at_steady_state():
    """The `graphs` stepper compiles the denoise step (Inductor on CPU; CUDA graphs on a
    GPU) and fills the static context buffers once, refilling them in place every frame."""
    torch._dynamo.reset()
    model = bench.load_pwm("width:32", CPU)
    step = bench.pwm_stepper(model, rows=2, device=CPU, compile_mode="default")
    with torch.no_grad():
        for _ in range(3):
            step()
    assert "default" in model._compiled_steps and len(model._static_contexts) == 1


def test_renderer_decode_kv_cache_stepper_decodes_one_latent_against_a_window():
    sys.path.insert(0, str(REPO / "packages" / "neural_renderer" / "tests"))
    from test_video_model import tiny_backbone

    from neural_renderer.video_model import VideoNeuralRenderer

    backbone = tiny_backbone(temporal_downsampling=2, attention_context=4)
    calls: list[tuple[int, int]] = []

    class FakeCodec:
        def decode_streaming(self, z, kv_caches, return_kv):
            cached = 0 if kv_caches is None else kv_caches[0][0].shape[1]
            calls.append((z.shape[1], cached))
            k = torch.zeros(z.shape[0], z.shape[1], 1, 1)
            return z.new_zeros(z.shape[0], z.shape[1] * 2, 3, 4, 4), [(k, k)]

    renderer = VideoNeuralRenderer.__new__(VideoNeuralRenderer)
    nn.Module.__init__(renderer)
    renderer.config, renderer.backbone, renderer.codec = backbone.config, backbone, FakeCodec()
    renderer.latent_mean, renderer.latent_std = torch.tensor(0.0), torch.tensor(1.0)
    render, decode = bench.renderer_steppers(
        renderer, 2, n_frames=4, decoder_context=3, device=CPU, decoder_kv_cache=True
    )
    with torch.no_grad():
        for _ in range(4):
            render()
            decode()
    assert calls[0][1] == 0 and calls[1:] == [(1, 2)] * 4


class FakeCodec:
    def decode(self, z):
        return z.new_zeros(z.shape[0], z.shape[1] * 2, 3, 4, 4)


def tiny_renderer():
    sys.path.insert(0, str(REPO / "packages" / "neural_renderer" / "tests"))
    from test_video_model import tiny_backbone

    from neural_renderer.video_model import VideoNeuralRenderer

    backbone = tiny_backbone(temporal_downsampling=2, attention_context=4)
    renderer = VideoNeuralRenderer.__new__(VideoNeuralRenderer)
    nn.Module.__init__(renderer)
    renderer.config, renderer.backbone, renderer.codec = backbone.config, backbone, FakeCodec()
    renderer.latent_mean, renderer.latent_std = torch.tensor(0.0), torch.tensor(1.0)
    return renderer


def tiny_dswm():
    """Table 1's DSWM recipe (relative anchored states with position RoPE, ego actions, maps)
    at toy size, on a 2x temporally downsampling fake codec."""
    sys.path.insert(0, str(REPO / "packages" / "dual_stream" / "tests"))
    from test_dual_stream_model import tiny_config

    from data.actions import ActionConfig
    from dual_stream.model import DualStreamBackbone, DualStreamModel

    config = tiny_config(
        attention_context=4, state_representation="relative", state_anchor=True,
        state_anchor_position_rope=True, action_conditioning="ego", dropout_action_prob=0.0,
        actions=ActionConfig(valid_keys=["W", "A", "S", "D"]), maps=("a", "b"),
    )  # fmt: skip
    model = DualStreamModel.__new__(DualStreamModel)
    nn.Module.__init__(model)
    model.config, model.codec = config, FakeCodec()
    model.backbone = DualStreamBackbone(
        config, latent_dim=8, latent_height=3, latent_width=4, temporal_downsampling=2
    )
    model.latent_mean, model.latent_std = torch.tensor(0.0), torch.tensor(1.0)
    model.config.noise_level, model.config.state_noise_level = bench.DSWM_NOISE
    return model.requires_grad_(False)


LAPS = {
    "pwm": {"transition_cache_append"},
    "scwm": {"transition_cache_append", "renderer_cache_append"},
    "vwm": {"world_model_cache_append"},
    "dswm": {"world_model_cache_append"},
}


@pytest.mark.parametrize("stack", sorted(LAPS))
def test_every_stack_times_a_steady_state_step(stack, monkeypatch):
    """Every stack, the DSWM included, builds at toy size, primes its cache, and the timed
    steps give per-step samples, percentiles, its cache-append laps, prefill and memory."""
    models: dict = {}
    if stack in ("pwm", "scwm"):
        models["pwm"] = bench.load_pwm("width:32", CPU)
    if stack == "scwm":
        models["renderer"] = tiny_renderer()
    if stack == "vwm":
        models["vwm"], models["inference"] = tiny_vwm(monkeypatch), {"n_diffusion_steps": 2}
    if stack == "dswm":
        models["dswm"] = tiny_dswm()
    bench.install_probes(models, CPU)
    ns = args(max_batch=2, iters=3)
    build, players_per_row = bench.builder({"stack": stack}, models, ns, CPU, None)
    rows, stopped = bench.batch_sweep(build, players_per_row, ns, CPU)
    assert [r["batch"] for r in rows] == [1, 2] and stopped == "max batch 2"
    for row in rows:
        assert LAPS[stack] | {"total", "gpu_total", *row["components_ms"]} == set(row["samples_ms"])
        assert all(len(v) == 3 for v in row["samples_ms"].values())
        assert set(row["latency_ms"]["total"]) == {"mean", "std", "p50", "p90", "p99", "min", "max"}
        assert row["prefill_ms"] > 0 and row["first_step_ms"] > 0
        assert {"peak_reserved_gb", "cache_gb", "workspace_gb", "resident_gb"} <= set(row)
    json.dumps(rows)


def test_main_writes_the_study_json_and_the_summary_reads_it(tmp_path, monkeypatch):
    """The CLI on CPU: eager and compiled items, a sampler-step item, the environment record
    and the compile-vs-eager check; then the summary turns them (plus a copy posing as the
    alone-on-the-node control, on another host) into its table and plots."""
    out = tmp_path / "shared"
    argv = ["bench_efficiency.py", "--device", "cpu", "--output-dir", str(out), "--stacks", "pwm",
            "--pwm-widths", "32", "--compile-modes", "eager,compile", "--sampler-steps", "2",
            "--batch-one-only", "--iters", "2", "--warmup", "1"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    torch._dynamo.reset()
    bench.main()
    names = sorted(p.stem for p in out.glob("bench_*.json"))
    assert names == [f"bench_pwm_w32_{m}{s}" for m in ("compile", "eager") for s in ("", "_s2")]
    item = json.loads((out / "bench_pwm_w32_compile.json").read_text())
    assert item["env"]["compile_mode"] == "compile" and item["env"]["active_ranks"] == 1
    assert item["weights_source"] == {"transition": "random_init"}
    check = item["equivalence"]["transition"]
    assert check["max_abs_diff"] <= 0.05 * check["reference_max_abs"]
    assert json.loads((out / "bench_pwm_w32_eager_s2.json").read_text())["sampler_steps"] == 2

    study = tmp_path / "study"
    for run, host, ranks in (("a", "node-a", 8), ("b", "node-b", 8), ("alone", "node-c", 1)):
        (study / run).mkdir(parents=True)
        for path in out.glob("bench_*.json"):
            data = json.loads(path.read_text())
            data["env"] |= {"host": host, "active_ranks": ranks}
            (study / run / path.name).write_text(json.dumps(data))
    figures = tmp_path / "figures"
    script = REPO / "scripts" / "figures" / "latency.py"
    cmd = [sys.executable, str(script), "--bench-dir", str(study), "--output-dir", str(figures)]
    subprocess.run(cmd, check=True)
    table = (figures / "latency.md").read_text()
    rows = [line for line in table.splitlines() if line.startswith("| pwm_w32_compile |")]
    assert len(rows) == 2  # the interference control and the spread across nodes
    assert len((figures / "latency.csv").read_text().splitlines()) == 1 + 3 * 4
    for plot in ("latency_vs_batch", "memory_vs_batch", "latency_vs_width"):
        assert (figures / f"{plot}.png").exists()
