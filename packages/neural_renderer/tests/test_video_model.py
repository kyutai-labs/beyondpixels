import json

import pytest
import torch

from data.physical_states import PhysicalStateSpec
from neural_renderer.video_model import (
    VideoNeuralRendererConfig,
    VideoRendererBackbone,
    append_caches,
    apply_guidance,
    keep_last,
)
from physical_world_model.physical_state_stats import save_final


def tiny_config(**overrides) -> VideoNeuralRendererConfig:
    defaults = {
        "hidden_dim": 32,
        "n_head": 2,
        "n_layers": 3,
        "time_attention_every": 2,
        "fps": 20,
        "n_sampling_steps": 4,
    }
    return VideoNeuralRendererConfig(**{**defaults, **overrides})


def tiny_backbone(temporal_downsampling: int = 1, **overrides) -> VideoRendererBackbone:
    return VideoRendererBackbone(
        tiny_config(**overrides),
        latent_dim=8,
        latent_height=3,
        latent_width=4,
        temporal_downsampling=temporal_downsampling,
    )


def make_inputs(b: int = 2, t: int = 6, seed: int = 0, temporal_downsampling: int = 1, **overrides):
    """`t` is latent frames; the states come at the video rate, `temporal_downsampling` of
    them per latent frame."""
    g = torch.Generator().manual_seed(seed)
    backbone = tiny_backbone(temporal_downsampling, **overrides)
    z_1 = torch.randn(b, t, backbone.n_tokens, backbone.latent_dim, generator=g)
    state = torch.randn(b, t * temporal_downsampling, backbone.spec.dim, generator=g)
    slot = torch.arange(b) % 4
    return backbone, z_1, state, slot


def rollout(backbone, state, slot, z_context, **kwargs) -> torch.Tensor:
    """`stream_latents` collected into (b, t_total, s, c), the prompt first."""
    frames = backbone.stream_latents(
        state, slot, z_context, kwargs.pop("n_steps", 3), "linear", **kwargs
    )
    return torch.cat([z_context, *frames], dim=1)


def randomize_output_layers(backbone: VideoRendererBackbone, seed: int):
    torch.manual_seed(seed)
    torch.nn.init.normal_(backbone.head.weight)
    torch.nn.init.normal_(backbone.final_modulation.weight)
    for module in backbone.blocks.modules():
        if hasattr(module, "projection"):
            torch.nn.init.normal_(module.projection.weight, std=0.02)


def test_output_shape_and_zero_init():
    backbone, z_1, state, slot = make_inputs()
    tau = torch.rand(z_1.shape[:2])
    out = backbone(z_1, state, slot, tau)
    assert out.shape == z_1.shape
    assert torch.equal(out, torch.zeros_like(out))


def test_layer_layout():
    backbone = tiny_backbone()
    has_time = [block.time_attn is not None for block in backbone.blocks]
    assert has_time == [True, False, True]  # every 2nd layer plus the last
    has_state = [
        block.state_attn is not None for block in tiny_backbone(state_attention_every=2).blocks
    ]
    assert has_state == [True, False, True]


def test_temporal_causality():
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=2)
    k = 3
    tau = torch.full(z_1.shape[:2], 0.5)
    out_ref = backbone(z_1, state, slot, tau)

    z_p, state_p, tau_p = z_1.clone(), state.clone(), tau.clone()
    z_p[:, k:] += 1.0
    state_p[:, k:] += 1.0
    tau_p[:, k:] = 0.9
    out = backbone(z_p, state_p, slot, tau_p)

    assert torch.allclose(out[:, :k], out_ref[:, :k], atol=1e-5)
    assert not torch.allclose(out[:, k:], out_ref[:, k:])


def test_per_frame_tau_is_local_backward():
    # A future frame's tau must not leak into past frames (causal temporal attention).
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=3)
    tau = torch.full(z_1.shape[:2], 0.5)
    out_ref = backbone(z_1, state, slot, tau)
    tau_p = tau.clone()
    tau_p[:, -1] = 0.1
    out = backbone(z_1, state, slot, tau_p)
    assert torch.allclose(out[:, :-1], out_ref[:, :-1], atol=1e-5)
    assert not torch.allclose(out[:, -1], out_ref[:, -1])


@pytest.mark.parametrize(
    "overrides,td",
    [
        ({}, 1),
        ({"attention_context": 3}, 1),
        ({"state_position_rope": True}, 1),
        ({"state_position_rope": True, "state_position_rope_ego_only": True}, 1),
        ({}, 2),
    ],
)
def test_streaming_matches_joint_forward(overrides, td):
    """A frame denoised with the kv-cache sees exactly what the joint forward shows it: clean
    past frames at tau = 1 plus itself at its own tau. Windowed, the trimmed cache and the
    cache-length-derived RoPE land on the offsets the mask keeps; with a temporally
    downsampling codec each latent frame reads its own video-rate states."""
    backbone, z, state, slot = make_inputs(
        t=4 if td > 1 else 6, temporal_downsampling=td, **overrides
    )
    randomize_output_layers(backbone, seed=5)
    t_ctx = z.shape[1] - 1
    tau = torch.ones(z.shape[:2])
    tau[:, -1] = 0.3
    out_joint = backbone(z, state, slot, tau)

    _, caches = backbone.forward_streaming(
        z[:, :t_ctx],
        backbone._state_window(state, 0, t_ctx),
        slot,
        torch.ones(2, t_ctx),
        return_kv=True,
    )
    if "attention_context" in overrides:
        assert all(c is None or c[0].shape[1] == 3 for c in caches)
    out_stream, _ = backbone.forward_streaming(
        z[:, t_ctx:], backbone._state_window(state, t_ctx), slot, tau[:, t_ctx:], kv_caches=caches
    )
    assert torch.allclose(out_stream, out_joint[:, t_ctx:], atol=1e-4)


def test_config_guards():
    with pytest.raises(ValueError, match="needs state_position_rope"):
        tiny_backbone(state_position_rope_ego_only=True)
    with pytest.raises(ValueError, match="narrows"):
        tiny_backbone(state_position_rope=True, state_position_rope_ball=True)
    with pytest.raises(AssertionError):  # states at 10 fps do not tile single-frame latents
        tiny_backbone(temporal_downsampling=1, states_fps=10)
    with pytest.raises(AssertionError):
        tiny_backbone(temporal_downsampling=2, states_fps=15)


def test_window_of_one_isolates_frames():
    # A one-frame window leaves temporal attention nothing but the frame itself, so the clip
    # decomposes into independent frames -- the attention_context=1 baseline.
    backbone, z, state, slot = make_inputs(attention_context=1)
    randomize_output_layers(backbone, seed=14)
    tau = torch.full(z.shape[:2], 0.5)
    out_ref = backbone(z, state, slot, tau)

    z_p, state_p = z.clone(), state.clone()
    z_p[:, :-1] += 1.0
    state_p[:, :-1] += 1.0
    out = backbone(z_p, state_p, slot, tau)

    assert torch.allclose(out[:, -1], out_ref[:, -1], atol=1e-5)
    assert not torch.allclose(out[:, 0], out_ref[:, 0])


def test_keep_last_handles_a_zero_window():
    # `t[:, -0:]` keeps everything, which would silently give the 1-frame arm full context.
    t = torch.randn(2, 5, 3)
    assert keep_last(t, None).shape[1] == 5
    assert keep_last(t, 3).shape[1] == 3
    assert keep_last(t, 0).shape[1] == 0
    assert keep_last(t, 9).shape[1] == 5


@pytest.mark.parametrize(
    "overrides,t_ctx,t_total,kwargs",
    [
        ({}, 2, 6, {}),
        ({"attention_context": 4}, 10, 14, {}),  # a prompt longer than the window
        ({"attention_context": 1}, 2, 6, {}),  # the 1-frame arm: a 0-frame cache
        ({"attention_context": 3}, 3, 20, {}),  # past the trained horizon
        ({}, 2, 6, {"cfg_scale": 2.0}),
        ({"maps": ("stadium", "outlaw")}, 2, 6, {"cfg_scale": 2.0, "map_id": torch.tensor([0, 1])}),
    ],
)
def test_rollout_keeps_the_prompt_and_stays_finite(overrides, t_ctx, t_total, kwargs):
    backbone = tiny_backbone(**overrides)
    randomize_output_layers(backbone, seed=15)
    state = torch.randn(2, t_total, backbone.spec.dim)
    slot = torch.arange(2) % 4
    z_context = torch.randn(2, t_ctx, backbone.n_tokens, backbone.latent_dim)
    out = rollout(backbone, state, slot, z_context, **kwargs)
    assert out.shape == (2, t_total, backbone.n_tokens, backbone.latent_dim)
    assert torch.equal(out[:, :t_ctx], z_context) and out.isfinite().all()


def test_noise_level_changes_the_rollout():
    # Caching a generated frame re-noised to tau=1-noise_level must differ from caching it as
    # the final diffusion step saw it, and both must stay finite.
    backbone, z, state, slot = make_inputs(attention_context=3)
    randomize_output_layers(backbone, seed=18)
    kw = {"n_steps": 3}

    torch.manual_seed(4)
    noised = rollout(backbone, state, slot, z[:, :2], noise_level=0.2, **kw)
    torch.manual_seed(4)
    merged = rollout(backbone, state, slot, z[:, :2], noise_level=None, **kw)

    assert noised.isfinite().all() and merged.isfinite().all()
    assert not torch.allclose(noised, merged)
    # The prompt is untouched either way; only generated frames are re-noised into the cache.
    assert torch.equal(noised[:, :2], z[:, :2]) and torch.equal(merged[:, :2], z[:, :2])


def test_append_caches_bounds_the_window():
    backbone = tiny_backbone(attention_context=3)
    caches = [
        None if block.time_attn is None else (torch.zeros(2, 0, 2, 16), torch.zeros(2, 0, 2, 16))
        for block in backbone.blocks
    ]
    for _ in range(10):
        step = [None if c is None else (torch.randn(2, 1, 2, 16),) * 2 for c in caches]
        caches = append_caches(caches, step, 3)
    lengths = {c[0].shape[1] for c in caches if c is not None}
    assert lengths == {3}
    assert any(c is None for c in caches)  # layers without temporal attention stay empty


def test_map_token_conditioning():
    backbone, z, state, slot = make_inputs(maps=("stadium", "outlaw"))
    features = backbone._pre_embed(state)
    t0 = backbone.state_tokenizer(features, slot, map_id=torch.tensor([0, 0]))
    t1 = backbone.state_tokenizer(features, slot, map_id=torch.tensor([1, 1]))
    # One extra entity, last in the set: differs across maps, leaves the others untouched.
    assert t0.shape[-2] == backbone.state_tokenizer.n_env + backbone.config.n_players + 1
    assert torch.equal(t0[..., :-1, :], t1[..., :-1, :])
    assert not torch.allclose(t0[..., -1, :], t1[..., -1, :])

    assert backbone.flow_matching_loss(z, state, slot, torch.tensor([0, 1])).isfinite()


def test_normalizer_loads_stats(tmp_path):
    g = torch.Generator().manual_seed(7)
    spec = PhysicalStateSpec()
    mean = torch.randn(spec.dim, generator=g)
    std = torch.rand(spec.dim, generator=g) + 0.5
    dmean = torch.randn(spec.dim, generator=g) * 0.1
    dstd = torch.rand(spec.dim, generator=g) * 0.2 + 0.05
    stats = {
        "mean": mean,
        "std": std,
        "min": mean - 3 * std,
        "max": mean + 3 * std,
        "delta_mean": dmean,
        "delta_std": dstd,
        "delta_min": (dmean - 3 * dstd).clamp_max(-0.01),
        "delta_max": (dmean + 3 * dstd).clamp_min(0.01),
    }
    path = tmp_path / "stats.safetensors"
    save_final(stats, path, {"field_names": json.dumps(spec.field_names)})

    backbone = tiny_backbone(stats_path=str(path))
    assert not torch.equal(backbone.normalizer.scale_abs, torch.ones(backbone.spec.dim))
    flags = backbone.spec.flag_indices()
    assert torch.equal(backbone.normalizer.scale_abs[flags], torch.ones(len(flags)))
    assert torch.equal(backbone.normalizer.center_abs[flags], torch.zeros(len(flags)))


def test_state_tokens_are_per_entity():
    backbone, _, state, slot = make_inputs()
    tokens = backbone.state_tokenizer(backbone._pre_embed(state), slot)
    # The game group, the ball, and one token per car slot.
    assert tokens.shape == (2, 6, 2 + backbone.config.n_players, backbone.config.hidden_dim)

    # The ego marker moves with the slot, so the same state renders differently per camera.
    other = backbone.state_tokenizer(backbone._pre_embed(state), (slot + 1) % 4)
    assert not torch.allclose(tokens, other)


def test_entity_columns_partition_the_state():
    # Every state column must land in exactly one entity token -- otherwise a field
    # silently goes missing.
    backbone = tiny_backbone()
    tokenizer = backbone.state_tokenizer
    columns = torch.cat([tokenizer.car_columns.reshape(-1), tokenizer.env_columns]).sort().values
    assert torch.equal(columns, torch.arange(backbone.spec.dim))
    assert sum(tokenizer.env_widths) == tokenizer.env_columns.shape[0]


def test_position_rope_hides_locations_from_the_encoders():
    backbone, _, state, slot = make_inputs(state_position_rope=True)
    tokenizer = backbone.state_tokenizer
    location = {i for i, n in enumerate(backbone.spec.field_names) if ".location." in n}
    encoder_cols = set(tokenizer.env_columns.tolist()) | set(
        tokenizer.car_columns.reshape(-1).tolist()
    )
    assert encoder_cols.isdisjoint(location)
    assert encoder_cols | location == set(range(backbone.spec.dim))

    tokens = tokenizer(backbone._pre_embed(state), slot)
    moved = state.clone()
    moved[..., sorted(location)] += 1000.0
    assert torch.equal(tokenizer(backbone._pre_embed(moved), slot), tokens)


def test_position_rope_phases():
    backbone, _, state, _slot = make_inputs(state_position_rope=True, maps=("a", "b"))
    tokenizer = backbone.state_tokenizer
    pos = tokenizer.positions(state)
    assert pos.shape == (2, 6, tokenizer.n_entities, 3)
    assert torch.equal(pos[..., 0, :], torch.zeros_like(pos[..., 0, :]))
    assert torch.equal(pos[..., -1, :], torch.zeros_like(pos[..., -1, :]))
    dropped = tokenizer.positions(state, drop_state=torch.tensor([True, False]))
    assert torch.equal(dropped[0], torch.zeros_like(dropped[0]))
    assert torch.equal(dropped[1], pos[1])

    cos, sin = backbone.state_rope(pos)
    assert cos.shape == (*pos.shape[:-1], backbone.state_rope.dim)
    assert torch.equal(cos[:, :, 0], torch.ones_like(cos[:, :, 0]))
    assert torch.equal(sin[:, :, 0], torch.zeros_like(sin[:, :, 0]))


def test_position_rope_reaches_the_output():
    backbone, z, state, slot = make_inputs(state_position_rope=True)
    randomize_output_layers(backbone, seed=19)
    tau = torch.full(z.shape[:2], 0.5)
    out_ref = backbone(z, state, slot, tau)

    location = [i for i, n in enumerate(backbone.spec.field_names) if n.startswith("ball.location")]
    moved = state.clone()
    moved[..., location] += 1000.0
    assert not torch.allclose(backbone(z, moved, slot, tau), out_ref, atol=1e-5)

    dropped = torch.ones(z.shape[0], dtype=torch.bool)
    assert torch.equal(
        backbone(z, state, slot, tau, drop_state=dropped),
        backbone(z, moved, slot, tau, drop_state=dropped),
    )


def test_state_dropout_removes_state_dependence():
    backbone, z, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=7)
    tau = torch.full(z.shape[:2], 0.5)

    dropped = torch.ones(z.shape[0], dtype=torch.bool)
    assert torch.equal(
        backbone(z, state, slot, tau, drop_state=dropped),
        backbone(z, state + 5.0, slot, tau, drop_state=dropped),
    )
    # ... and with the state kept, it genuinely reaches the output.
    assert not torch.allclose(
        backbone(z, state, slot, tau), backbone(z, state + 5.0, slot, tau), atol=1e-5
    )


def test_guidance_matches_two_separate_passes():
    # The batched cond/uncond trick must reproduce what two unguided forwards would give.
    backbone, z, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=9)
    b = z.shape[0]
    tau = torch.full(z.shape[:2], 0.3)
    scale = 2.5

    v_cond = backbone(z, state, slot, tau, drop_state=torch.zeros(b, dtype=torch.bool))
    v_uncond = backbone(z, state, slot, tau, drop_state=torch.ones(b, dtype=torch.bool))
    expected = v_uncond + scale * (v_cond - v_uncond)

    state_g, slot_g, _, drop_state = backbone._guided_inputs(state, slot, scale)
    assert drop_state.tolist() == [False] * b + [True] * b
    pred = backbone(z.repeat(2, 1, 1, 1), state_g, slot_g, tau.repeat(2, 1), drop_state=drop_state)
    assert torch.allclose(apply_guidance(pred, scale), expected, atol=1e-5)


def test_forward_from_precomputed_latents():
    """`batch.latents` (raw codec output) trains through the same normalization the encoder
    path applies, so precomputed and freshly encoded latents give the same loss."""
    from torch import nn

    from data.batch import Batch
    from neural_renderer.video_model import VideoNeuralRenderer

    backbone, _z_1, state, slot = make_inputs(b=2, t=4)
    model = VideoNeuralRenderer.__new__(VideoNeuralRenderer)
    nn.Module.__init__(model)
    model.config, model.backbone = backbone.config, backbone
    model.latent_mean, model.latent_std = torch.tensor(0.5), torch.tensor(2.0)
    raw = torch.randn(2, 4, backbone.latent_dim, backbone.latent_height, backbone.latent_width)

    torch.manual_seed(0)
    from_latents = model(Batch(latents=raw, physical_states=state, slot=slot))["loss_total"]
    torch.manual_seed(0)
    expected = backbone.flow_matching_loss(model.normalize_latents(raw), state, slot)
    assert torch.equal(from_latents, expected)
    assert model.normalize_latents(raw).shape == (2, 4, backbone.n_tokens, backbone.latent_dim)
    assert torch.allclose(model.normalize_latents(raw)[0, 0, 0], (raw[0, 0, :, 0, 0] - 0.5) / 2.0)


def test_rollout_decoder_kv_cache_decodes_each_frame_once():
    """With `decoder_kv_cache`, the rollout decodes the prompt jointly and then every
    generated latent exactly once through a cache windowed to decoder_context - 1 frames;
    without it, each frame re-decodes a decoder_context-latent window."""
    from torch import nn

    from neural_renderer.video_model import VideoNeuralRenderer

    backbone, _, state, slot = make_inputs(b=1, t=8, seed=3, attention_context=2)
    calls: list[tuple[str, int, int]] = []  # (path, latent frames in, cached frames)

    class FakeCodec:
        def decode(self, z):
            calls.append(("window", z.shape[1], 0))
            return z.new_zeros(z.shape[0], z.shape[1], 3, 4, 4)

        def decode_streaming(self, z, kv_caches, return_kv):
            cached = 0 if kv_caches is None else kv_caches[0][0].shape[1]
            calls.append(("cache", z.shape[1], cached))
            k = torch.zeros(1, z.shape[1], 1, 1)
            return z.new_zeros(z.shape[0], z.shape[1], 3, 4, 4), [(k, k)]

    model = VideoNeuralRenderer.__new__(VideoNeuralRenderer)
    nn.Module.__init__(model)
    model.config, model.backbone, model.codec = backbone.config, backbone, FakeCodec()
    model.latent_mean, model.latent_std = torch.tensor(0.0), torch.tensor(1.0)
    z_ctx = torch.randn(1, 3, backbone.n_tokens, backbone.latent_dim)
    model.encode_frames = lambda video: z_ctx  # type: ignore[method-assign]

    video = torch.zeros(1, 3, 3, 4, 4)
    out = model.sample_rollout_streaming(video, state, slot, decoder_context=3, n_steps=2)
    assert out.shape == (1, 8, 3, 4, 4)
    assert calls[0] == ("window", 3, 0) and all(c == ("window", 3, 0) for c in calls[1:])
    assert len(calls) == 1 + 5

    calls.clear()
    out = model.sample_rollout_streaming(
        video, state, slot, decoder_context=3, n_steps=2, decoder_kv_cache=True
    )
    assert out.shape == (1, 8, 3, 4, 4)
    assert calls[0] == ("cache", 3, 0)  # the prompt, jointly, seeding the cache
    assert calls[1:] == [("cache", 1, 2)] * 5  # one latent per call, a 2-frame window behind it


def test_downsampled_latents_read_states_at_the_video_rate():
    backbone, z, state, slot = make_inputs(t=5, temporal_downsampling=2)
    assert state.shape[1] == 10
    out = backbone(z, state, slot, torch.rand(z.shape[:2]))
    assert out.shape == z.shape
    with pytest.raises(AssertionError, match="state frames for"):
        backbone(z, state[:, :-2], slot, torch.rand(z.shape[:2]))


def test_each_latent_frame_sees_both_of_its_state_frames():
    """Both video frames of a latent reach it, and the sub-frame embedding tells them apart:
    swapping the pair is a different conditioning, not the same set."""
    backbone, z, state, slot = make_inputs(t=4, temporal_downsampling=2)
    randomize_output_layers(backbone, seed=7)
    tau = torch.full(z.shape[:2], 0.5)
    out = backbone(z, state, slot, tau)

    swapped = state.clone()
    swapped[:, 0::2], swapped[:, 1::2] = state[:, 1::2], state[:, 0::2]
    assert not torch.allclose(backbone(z, swapped, slot, tau), out, atol=1e-6)

    # The second frame of a pair is conditioning too: changing it alone moves the output.
    changed = state.clone()
    changed[:, 1] += 1.0
    assert not torch.allclose(backbone(z, changed, slot, tau), out, atol=1e-6)


def test_downsampled_temporal_causality():
    """Causality is in latent time: the states of latent frame k are its own video frames."""
    backbone, z, state, slot = make_inputs(t=5, temporal_downsampling=2)
    randomize_output_layers(backbone, seed=11)
    k = 2
    tau = torch.full(z.shape[:2], 0.5)
    out_ref = backbone(z, state, slot, tau)

    state_p = state.clone()
    state_p[:, 2 * k :] += 1.0
    out = backbone(z, state_p, slot, tau)
    assert torch.allclose(out[:, :k], out_ref[:, :k], atol=1e-5)
    assert not torch.allclose(out[:, k:], out_ref[:, k:])


def ego_only_inputs(**overrides):
    return make_inputs(state_position_rope=True, state_position_rope_ego_only=True, **overrides)


def test_ego_only_rope_phases_only_the_ego_car():
    backbone, _, state, slot = ego_only_inputs()
    tokenizer = backbone.state_tokenizer
    pos = tokenizer.positions(state, slot=slot)
    assert pos.shape == (2, 6, tokenizer.n_entities, 3)
    for b, s in enumerate(slot.tolist()):
        ego = tokenizer.n_env + s
        assert not torch.equal(pos[b, :, ego], torch.zeros_like(pos[b, :, ego]))
        others = [i for i in range(tokenizer.n_entities) if i != ego]
        assert torch.equal(pos[b, :, others], torch.zeros_like(pos[b, :, others]))


def test_ego_only_rope_keeps_the_others_locations_in_the_token():
    """The ego's location leaves its token's content for the rotary phase; every other
    entity's stays in the token the latents read as key and value."""
    backbone, _, state, slot = ego_only_inputs()
    tokenizer = backbone.state_tokenizer
    location = sorted(i for i, n in enumerate(backbone.spec.field_names) if ".location." in n)
    encoder_cols = set(tokenizer.env_columns.tolist()) | set(
        tokenizer.car_columns.reshape(-1).tolist()
    )
    assert encoder_cols.issuperset(location)  # unlike the all-entity phase, they are kept

    tokens = tokenizer(backbone._pre_embed(state), slot)
    n_cars = tokenizer.car_columns.shape[0]
    for b, ego in enumerate(slot.tolist()):
        moved = state.clone()
        moved[b][:, tokenizer.car_columns[ego][tokenizer.car_location_index]] += 1000.0
        assert torch.equal(tokenizer(backbone._pre_embed(moved), slot)[b], tokens[b])

        other = (ego + 1) % n_cars
        moved = state.clone()
        moved[b][:, tokenizer.car_columns[other][tokenizer.car_location_index]] += 1000.0
        assert not torch.equal(tokenizer(backbone._pre_embed(moved), slot)[b], tokens[b])


def test_states_fps_holds_the_last_state_of_each_latent_frame():
    backbone, z_1, state, slot = make_inputs(temporal_downsampling=2, states_fps=10)
    randomize_output_layers(backbone, seed=1)
    held = state.clone()
    held[:, 0::2] = state[:, 1::2]
    tau = torch.full(z_1.shape[:2], 0.5)
    torch.manual_seed(0)
    out = backbone(z_1, state, slot, tau)
    torch.manual_seed(0)
    out_held = backbone(z_1, held, slot, tau)
    torch.manual_seed(0)
    out_first = backbone(z_1, state[:, 0::2].repeat_interleave(2, dim=1), slot, tau)
    torch.testing.assert_close(out, out_held)
    assert not torch.allclose(out, out_first)


def ego_ball_inputs(**overrides):
    return ego_only_inputs(state_position_rope_ball=True, **overrides)


def test_ego_ball_rope_phases_the_ego_car_and_the_ball():
    backbone, _, state, slot = ego_ball_inputs()
    tokenizer = backbone.state_tokenizer
    pos = tokenizer.positions(state, slot=slot)
    ball = [name for name, _ in backbone.spec.entity_index_groups()].index("ball")
    for b, s in enumerate(slot.tolist()):
        phased = {tokenizer.n_env + s, ball}
        for i in range(tokenizer.n_entities):
            is_zero = torch.equal(pos[b, :, i], torch.zeros_like(pos[b, :, i]))
            assert is_zero == (i not in phased), i


def test_ego_ball_rope_takes_the_ball_location_out_of_its_token():
    backbone, _, state, slot = ego_ball_inputs()
    tokenizer = backbone.state_tokenizer
    ball_location = [i for i, n in enumerate(backbone.spec.field_names) if "ball.location" in n]
    assert not set(tokenizer.env_columns.tolist()) & set(ball_location)
    tokens = tokenizer(backbone._pre_embed(state), slot)
    moved = state.clone()
    moved[..., ball_location] += 1000.0
    assert torch.equal(tokenizer(backbone._pre_embed(moved), slot), tokens)
    # The other cars still carry their location as content.
    n_cars = tokenizer.car_columns.shape[0]
    for b, ego in enumerate(slot.tolist()):
        other = (ego + 1) % n_cars
        moved = state.clone()
        moved[b][:, tokenizer.car_columns[other][tokenizer.car_location_index]] += 1000.0
        assert not torch.equal(tokenizer(backbone._pre_embed(moved), slot)[b], tokens[b])
