import json

import pytest
import torch

from data.actions import ActionConfig, ActionTensors
from data.batch import Batch
from data.physical_states import PhysicalStateSpec
from dual_stream.model import (
    MODES,
    DualCaches,
    DualStreamBackbone,
    DualStreamConfig,
    DualStreamModel,
)
from physical_world_model.physical_state_stats import save_final


def tiny_config(**overrides) -> DualStreamConfig:
    defaults = {
        "hidden_dim": 32,
        "n_head": 2,
        "n_layers": 3,
        "time_attention_every": 2,
        "fps": 20,
        "state_hidden_dim": 16,
        "n_sampling_steps": 4,
    }
    return DualStreamConfig(**{**defaults, **overrides})


def tiny_backbone(**overrides) -> DualStreamBackbone:
    return DualStreamBackbone(
        tiny_config(**overrides), latent_dim=8, latent_height=3, latent_width=4
    )


def make_inputs(b: int = 2, t: int = 6, seed: int = 0, **overrides):
    """A backbone plus clean latents, a *whitened* state, and slots.

    The state is whitened rather than raw, because that is what every entry point below the
    loss consumes -- `flow_matching_loss` is the one place that does the encoding.
    """
    g = torch.Generator().manual_seed(seed)
    backbone = tiny_backbone(**overrides)
    z_1 = torch.randn(b, t, backbone.n_tokens, backbone.latent_dim, generator=g)
    state = torch.randn(b, t, backbone.spec.dim, generator=g)
    slot = torch.arange(b) % 4
    return backbone, z_1, state, slot


def relative_inputs(b: int = 2, t: int = 6, seed: int = 0, **overrides):
    """A relative-flow-space backbone plus clean latents, *raw* states, and slots.

    Raw rather than whitened, unlike `make_inputs`: a relative flow space encodes each frame as a
    step from the one before it, so the entry points take the sequence and derive both the step
    and the anchor from it.
    """
    g = torch.Generator().manual_seed(seed)
    backbone = tiny_backbone(state_representation="relative", state_anchor=True, **overrides)
    z_1 = torch.randn(b, t, backbone.n_tokens, backbone.latent_dim, generator=g)
    raw = torch.randn(b, t, backbone.spec.dim, generator=g)
    slot = torch.arange(b) % 4
    return backbone, z_1, raw, slot


def anchored_inputs(b: int = 2, t: int = 6, seed: int = 0, **overrides):
    """An anchored *absolute* backbone plus clean latents, *raw* states, and slots.

    Raw for the same reason `relative_inputs` is: the anchor is derived from the sequence.
    """
    g = torch.Generator().manual_seed(seed)
    backbone = tiny_backbone(state_anchor=True, **overrides)
    z_1 = torch.randn(b, t, backbone.n_tokens, backbone.latent_dim, generator=g)
    raw = torch.randn(b, t, backbone.spec.dim, generator=g)
    slot = torch.arange(b) % 4
    return backbone, z_1, raw, slot


def randomize_output_layers(backbone: DualStreamBackbone, seed: int):
    """Lift both streams off their zero init, so their outputs can actually be compared."""
    torch.manual_seed(seed)
    torch.nn.init.normal_(backbone.head.weight)
    torch.nn.init.normal_(backbone.final_modulation.weight)
    for name, module in backbone.named_modules():
        if hasattr(module, "projection") and name.endswith("_ln"):
            torch.nn.init.normal_(module.projection.weight, std=0.02)
    for head in (*backbone.state_head.env_heads, backbone.state_head.car_head):
        torch.nn.init.normal_(head.weight, std=0.5)
    torch.nn.init.normal_(backbone.state_head.final_modulation.weight, std=0.02)


def test_output_shapes_and_zero_init():
    backbone, z_1, state, slot = make_inputs()
    tau = torch.rand(z_1.shape[:2])
    v_video, v_state = backbone(z_1, state, slot, tau, tau)
    assert v_video.shape == z_1.shape
    assert v_state.shape == state.shape
    # Both heads are zero-initialized, so a warm start begins as exactly its donor.
    assert torch.equal(v_video, torch.zeros_like(v_video))
    assert torch.equal(v_state, torch.zeros_like(v_state))


def test_temporal_causality_in_both_streams():
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=2)
    k = 3
    tau = torch.full(z_1.shape[:2], 0.5)
    ref_video, ref_state = backbone(z_1, state, slot, tau, tau)

    z_p, state_p, tau_p = z_1.clone(), state.clone(), tau.clone()
    z_p[:, k:] += 1.0
    state_p[:, k:] += 1.0
    tau_p[:, k:] = 0.9
    out_video, out_state = backbone(z_p, state_p, slot, tau_p, tau_p)

    # Cross-stream attention is within-frame, so perturbing the future must not reach the past
    # through either stream.
    assert torch.allclose(out_video[:, :k], ref_video[:, :k], atol=1e-5)
    assert torch.allclose(out_state[:, :k], ref_state[:, :k], atol=1e-5)
    assert not torch.allclose(out_video[:, k:], ref_video[:, k:])
    assert not torch.allclose(out_state[:, k:], ref_state[:, k:])


def test_streams_read_each_other():
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=3)
    tau = torch.full(z_1.shape[:2], 0.5)
    ref_video, ref_state = backbone(z_1, state, slot, tau, tau)

    assert not torch.allclose(backbone(z_1, state + 3.0, slot, tau, tau)[0], ref_video)
    assert not torch.allclose(backbone(z_1 + 3.0, state, slot, tau, tau)[1], ref_state)


def test_each_stream_sees_the_others_noise_level():
    # A stream that cannot see how noisy its neighbour is cannot know how far to trust it, and
    # then teacher forcing means nothing at sampling time.
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=4)
    half = torch.full(z_1.shape[:2], 0.5)
    ones = torch.ones_like(half)

    assert not torch.allclose(
        backbone(z_1, state, slot, half, ones)[0],
        backbone(z_1, state, slot, half, half)[0],
    ), "the video stream ignores tau_state"
    assert not torch.allclose(
        backbone(z_1, state, slot, ones, half)[1],
        backbone(z_1, state, slot, half, half)[1],
    ), "the state stream ignores tau_video"


def test_per_frame_tau_is_local():
    # A future frame's tau must not leak into past frames, in either stream.
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=5)
    tau = torch.full(z_1.shape[:2], 0.5)
    ref_video, ref_state = backbone(z_1, state, slot, tau, tau)
    tau_p = tau.clone()
    tau_p[:, -1] = 0.1
    out_video, out_state = backbone(z_1, state, slot, tau_p, tau_p)
    assert torch.allclose(out_video[:, :-1], ref_video[:, :-1], atol=1e-5)
    assert torch.allclose(out_state[:, :-1], ref_state[:, :-1], atol=1e-5)
    assert not torch.allclose(out_video[:, -1], ref_video[:, -1])
    assert not torch.allclose(out_state[:, -1], ref_state[:, -1])


def test_mode_mixture_reaches_every_corner():
    backbone = tiny_backbone()
    seen = set()
    for _ in range(4):
        tau_video, tau_state, mode = backbone.sample_taus(64, 6, torch.device("cpu"))
        seen |= set(mode.tolist())
        # A teacher-forced stream is pinned to 1 across the whole clip, not per frame.
        for i in (mode == MODES.index("predict_video")).nonzero().flatten():
            assert torch.all(tau_state[i] == 1.0)
        for i in (mode == MODES.index("predict_state")).nonzero().flatten():
            assert torch.all(tau_video[i] == 1.0)
    assert seen == set(range(len(MODES)))


def test_mode_weights_can_select_a_single_mode():
    # (1, 0, 0) is the state-conditioned renderer this model grew out of.
    backbone = tiny_backbone(mode_weights=(1.0, 0.0, 0.0))
    tau_video, tau_state, mode = backbone.sample_taus(32, 6, torch.device("cpu"))
    assert torch.all(mode == MODES.index("predict_video"))
    assert torch.all(tau_state == 1.0)
    assert torch.all(tau_video < 1.0)


def test_teacher_forced_streams_are_left_out_of_their_own_loss():
    # At tau=1 a stream's input already is its clean value, so "predict x_1 - x_0" is a
    # degenerate target. Scoring it would swamp the real loss with irreducible noise.
    backbone, z_1, state, slot = make_inputs(b=8, t=4, mode_weights=(1.0, 0.0, 0.0))
    torch.manual_seed(7)
    losses = backbone.flow_matching_loss(z_1, state, slot)[0]
    # Every sample teacher-forces the state, so the state stream has no signal at all.
    assert losses["loss_state"] == 0.0
    assert losses["loss_video"] > 0.0

    state_only, z_1, state, slot = make_inputs(b=8, t=4, mode_weights=(0.0, 1.0, 0.0))
    torch.manual_seed(7)
    losses = state_only.flow_matching_loss(z_1, state, slot)[0]
    assert losses["loss_video"] == 0.0
    assert losses["loss_state"] > 0.0


def test_per_frame_errors_average_back_to_the_losses():
    # The scatter evaluation logs must be the same numbers the losses report, or the plot
    # describes something other than the metric it sits next to.
    backbone, z_1, state, slot = make_inputs(b=4, t=4)
    torch.manual_seed(7)
    losses, per_frame = backbone.flow_matching_loss(z_1, state, slot)

    for stream, (tau, err, scored) in per_frame.streams().items():
        assert tau.shape == err.shape == scored.shape == (4, 4)
        # A stream is scored exactly where it was noised, and never at tau = 1.
        assert torch.equal(scored, tau < 1.0)
        assert torch.allclose(err[scored].mean(), losses[f"loss_{stream}"], atol=1e-6)


def test_per_frame_errors_drop_teacher_forced_frames():
    backbone, z_1, state, slot = make_inputs(b=8, t=4, mode_weights=(1.0, 0.0, 0.0))
    torch.manual_seed(7)
    _, per_frame = backbone.flow_matching_loss(z_1, state, slot)
    # Every sample teacher-forces the state, so its scatter is empty and the video's is full.
    assert not per_frame.scored_state.any()
    assert per_frame.scored_video.all()


def test_video_loss_matches_plain_mse_when_nothing_is_teacher_forced():
    # The masking must be a no-op in the arm that has no teacher-forced video, so the video
    # number stays comparable to the renderer baseline's.
    backbone, z_1, state, slot = make_inputs(b=4, t=4, mode_weights=(1.0, 0.0, 0.0))
    torch.manual_seed(7)
    losses = backbone.flow_matching_loss(z_1, state, slot)[0]

    # Replay the same RNG sequence to recover the exact noise and taus the loss drew.
    torch.manual_seed(7)
    s_1 = backbone.state_flow.encode(state)
    z_0 = torch.randn_like(z_1)
    s_0 = torch.randn_like(s_1)
    tau_video, tau_state, _ = backbone.sample_taus(4, 4, z_1.device)
    assert torch.all(tau_video < 1.0)
    z_t = tau_video[:, :, None, None] * z_1 + (1 - tau_video[:, :, None, None]) * z_0
    s_t = tau_state[:, :, None] * s_1 + (1 - tau_state[:, :, None]) * s_0
    pred_video, _ = backbone(z_t, s_t, slot, tau_video, tau_state)
    expected = torch.nn.functional.mse_loss(pred_video.float(), (z_1 - z_0).float())
    assert torch.allclose(losses["loss_video"], expected, atol=1e-6)


def test_state_loss_weight_scales_the_total():
    backbone, z_1, state, slot = make_inputs()
    torch.manual_seed(7)
    losses = backbone.flow_matching_loss(z_1, state, slot)[0]
    expected = losses["loss_video"] + 1.0 * losses["loss_state"]
    assert torch.allclose(losses["loss_total"], expected, atol=1e-6)

    heavy, z_1, state, slot = make_inputs(state_loss_weight=3.0)
    torch.manual_seed(7)
    losses = heavy.flow_matching_loss(z_1, state, slot)[0]
    expected = losses["loss_video"] + 3.0 * losses["loss_state"]
    assert torch.allclose(losses["loss_total"], expected, atol=1e-6)


def streaming_variant(variant: str):
    """(backbone, latents, whitened states, slot, per-frame conditioning kwargs) for one of
    the state encodings / conditionings the streamed rollout has to reproduce exactly."""
    if variant in ("absolute", "windowed"):
        backbone, z, s_1, slot = make_inputs(attention_context=3 if variant == "windowed" else None)
        return backbone, z, s_1, slot, {}
    if variant == "actions":
        backbone, z, s_1, slot, actions = action_inputs()
        return backbone, z, s_1, slot, {"action_cond": backbone.encode_actions(actions, z.shape[1])}
    inputs = relative_inputs if variant.startswith("relative") else anchored_inputs
    rope = variant.endswith("rope")
    backbone, z, raw, slot = inputs(state_anchor_position_rope=rope)
    s_1, anchor = backbone.state_flow.encode_clip(spread_locations(backbone, raw) if rope else raw)
    return backbone, z, s_1, slot, {"anchor": anchor}


@pytest.mark.parametrize(
    "variant",
    ["absolute", "windowed", "relative", "anchored", "actions", "relative_rope", "anchored_rope"],
)
def test_streaming_matches_joint_forward(variant):
    """A frame denoised against the kv-caches sees exactly what the joint forward shows it --
    clean past frames at tau = 1 plus itself at its own tau, in both streams, anchors and
    actions included; windowed, the trimmed caches and the cache-length-derived RoPE land on
    the offsets the mask keeps."""
    backbone, z, s_1, slot, cond = streaming_variant(variant)
    randomize_output_layers(backbone, seed=7)
    t_ctx = z.shape[1] - 1
    tau = torch.ones(z.shape[:2])
    tau[:, -1] = 0.3
    joint_video, joint_state = backbone(z, s_1, slot, tau, tau, **cond)

    ones = torch.ones(2, t_ctx)
    prompt = {k: v[:, :t_ctx] for k, v in cond.items()}
    _, _, caches = backbone.forward_streaming(
        z[:, :t_ctx], s_1[:, :t_ctx], slot, ones, ones, return_kv=True, **prompt
    )
    if variant == "windowed":
        e = backbone.state_tokenizer.n_entities
        assert caches.n_frames == 3 and all(c[0].shape[1] == 3 * e for c in caches.state)
    last = tau[:, t_ctx:]
    out_video, out_state, _ = backbone.forward_streaming(
        z[:, t_ctx:], s_1[:, t_ctx:], slot, last, last, caches=caches,
        **{k: v[:, t_ctx:] for k, v in cond.items()},
    )  # fmt: skip
    assert torch.allclose(out_video, joint_video[:, t_ctx:], atol=1e-4)
    assert torch.allclose(out_state, joint_state[:, t_ctx:], atol=1e-4)


@pytest.mark.parametrize("variant", ["absolute", "teacher_forced_video", "relative", "actions"])
def test_every_parameter_gets_a_gradient(variant):
    """Both streams run whatever the mode, and the action dropout tokens stay in the graph
    whether or not their coin came up, so no parameter is left without a gradient -- which is
    what DDP's gradient check would kill the run over. A state-only sample (mixed modality)
    does not change that."""
    actions, flags = None, {}
    if variant == "relative":
        backbone, z, state, slot = relative_inputs(b=3, t=4)
    elif variant == "actions":
        backbone, z, state, slot, actions = action_inputs(dropout_action_prob=0.1)
        flags = {"has_video": torch.tensor([True, False]), "has_state": torch.tensor([True, True])}
    else:
        weights = (1.0, 0.0, 0.0) if variant == "teacher_forced_video" else (0.4, 0.2, 0.4)
        backbone, z, state, slot = make_inputs(b=3, t=4, mode_weights=weights)
    backbone.flow_matching_loss(z, state, slot, None, actions, **flags)[0]["loss_total"].backward()
    assert [n for n, p in backbone.named_parameters() if p.grad is None] == []


def test_window_of_one_isolates_frames():
    # A one-frame window leaves temporal attention nothing but the frame itself, so the clip
    # decomposes into independent frames -- the attention_context=1 baseline.
    backbone, z, state, slot = make_inputs(attention_context=1)
    randomize_output_layers(backbone, seed=9)
    tau = torch.full(z.shape[:2], 0.5)
    ref_video, ref_state = backbone(z, state, slot, tau, tau)

    z_p, state_p = z.clone(), state.clone()
    z_p[:, :-1] += 1.0
    state_p[:, :-1] += 1.0
    out_video, out_state = backbone(z_p, state_p, slot, tau, tau)

    assert torch.allclose(out_video[:, -1], ref_video[:, -1], atol=1e-5)
    assert torch.allclose(out_state[:, -1], ref_state[:, -1], atol=1e-5)
    assert not torch.allclose(out_video[:, 0], ref_video[:, 0])


def _plain_inputs():
    backbone, z, state, slot = make_inputs()
    return backbone, z, backbone.state_flow.decode(state), slot, {}


def _action_inputs():
    backbone, z, state, slot, actions = action_inputs(t=5)
    return backbone, z, state, slot, {"actions": actions}


def _rope_inputs():
    backbone, z, raw, slot = anchored_inputs(state_anchor_position_rope=True)
    return backbone, z, spread_locations(backbone, raw), slot, {}


def _windowed_inputs(attention_context: int, t: int, **kwargs):
    def build():
        backbone, z, state, slot = make_inputs(t=t, attention_context=attention_context)
        return backbone, z, backbone.state_flow.decode(state), slot, kwargs

    return build


ROLLOUT_VARIANTS = {
    "absolute": _plain_inputs,
    "guided": _windowed_inputs(None, 6, cfg_scale=2.0),
    "window_of_one": _windowed_inputs(1, 6),  # a 0-frame cache, every frame alone
    "past_the_trained_horizon": _windowed_inputs(3, 12),
    "relative": lambda: (*relative_inputs(), {}),
    "anchored": lambda: (*anchored_inputs(), {}),
    "actions": _action_inputs,
    "anchor_rope": _rope_inputs,
}


@pytest.mark.parametrize("variant", ROLLOUT_VARIANTS)
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_rolls_out(mode, variant):
    backbone, z, raw, slot, kwargs = ROLLOUT_VARIANTS[variant]()
    randomize_output_layers(backbone, seed=10)
    z_out, s_out = backbone.sample_streaming(
        slot,
        z,
        raw,
        n_context=2,
        teacher_video=mode == "predict_state",
        teacher_state=mode == "predict_video",
        n_steps=3,
        schedule_type="linear",
        **kwargs,
    )
    assert z_out.shape == z.shape and s_out.shape == raw.shape
    assert z_out.isfinite().all() and s_out.isfinite().all()
    # The prompt is never regenerated, and its states come back as the truth that primed it.
    assert torch.equal(z_out[:, :2], z[:, :2])
    assert torch.equal(s_out[:, :2], raw[:, :2])


def test_teacher_forced_video_is_returned_untouched():
    backbone, z, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=11)
    z_out, s_out = backbone.sample_streaming(
        slot,
        z,
        backbone.state_flow.decode(state),
        n_context=2,
        teacher_video=True,
        teacher_state=False,
        n_steps=3,
        schedule_type="linear",
    )
    assert torch.equal(z_out, z)
    # ... while the state really was generated past the prompt.
    assert not torch.allclose(s_out[:, 2:], backbone.state_flow.decode(state)[:, 2:])


def test_teacher_forcing_both_streams_is_rejected():
    backbone, z, state, slot = make_inputs()
    with pytest.raises(AssertionError, match="nothing left to sample"):
        next(backbone.stream(slot, z, state, 2, True, True, n_steps=2, schedule_type="linear"))


def test_sampled_states_land_on_the_manifold():
    # A generated state frame is projected before anything reads it: flags binary, quaternions
    # unit norm. Without that, the rollout conditions on a state that cannot exist.
    backbone, z, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=12)
    flow = backbone.state_flow
    _, s_out = backbone.sample_streaming(
        slot,
        z,
        flow.decode(state),
        n_context=2,
        teacher_video=True,
        teacher_state=False,
        n_steps=3,
        schedule_type="linear",
    )
    generated = s_out[:, 2:]
    flags = generated[..., flow.flag_mask]
    assert torch.all((flags == 0) | (flags == 1))
    for group in flow.quat_groups:
        norms = generated[..., group].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_noise_level_changes_the_rollout():
    # Caching a generated frame re-noised to tau=1-noise_level must differ from caching it as
    # the final diffusion step saw it, and both must stay finite.
    backbone, z, state, slot = make_inputs(attention_context=3)
    randomize_output_layers(backbone, seed=17)
    raw_state = backbone.state_flow.decode(state)
    # attention_context=3 gives the caches a 2-frame window.
    kw = {"n_steps": 3, "schedule_type": "linear", "teacher_video": False, "teacher_state": True}

    torch.manual_seed(4)
    noised, _ = backbone.sample_streaming(
        slot, z, raw_state, 2, noise_level=0.2, state_noise_level=0.2, **kw
    )
    torch.manual_seed(4)
    merged, _ = backbone.sample_streaming(
        slot, z, raw_state, 2, noise_level=None, state_noise_level=None, **kw
    )

    assert noised.isfinite().all() and merged.isfinite().all()
    assert not torch.allclose(noised, merged)
    # The prompt is untouched either way; only generated frames are re-noised into the cache.
    assert torch.equal(noised[:, :2], z[:, :2]) and torch.equal(merged[:, :2], z[:, :2])


def test_dual_caches_bound_the_window():
    backbone = tiny_backbone(attention_context=3)
    e = backbone.state_tokenizer.n_entities
    caches = DualCaches(
        [
            None if block.time_attn is None else (torch.zeros(2, 0, 2, 16),) * 2
            for block in backbone.blocks
        ],
        [(torch.zeros(2, 0, 2, 8),) * 2 for _ in backbone.state_blocks],
        e,
    )
    for _ in range(10):
        step = DualCaches(
            [None if c is None else (torch.randn(2, 1, 2, 16),) * 2 for c in caches.video],
            [(torch.randn(2, e, 2, 8),) * 2 for _ in caches.state],
            e,
        )
        caches = caches.append(step, 3)
    assert {c[0].shape[1] for c in caches.video if c is not None} == {3}
    assert {c[0].shape[1] for c in caches.state} == {3 * e}
    assert any(c is None for c in caches.video)  # layers without temporal attention stay empty
    assert caches.n_frames == 3


def test_map_token_conditioning():
    backbone, z, state, slot = make_inputs(maps=("stadium", "outlaw"))
    tau_tokens = torch.zeros(2, 6, 1, backbone.config.state_dim_hidden)
    t0 = backbone.state_tokenizer(state, slot, tau_tokens, map_id=torch.tensor([0, 0]))
    t1 = backbone.state_tokenizer(state, slot, tau_tokens, map_id=torch.tensor([1, 1]))
    # One extra entity, last in the set: differs across maps, leaves the others untouched.
    assert t0.shape[-2] == backbone.state_tokenizer.n_env + backbone.config.n_players + 1
    assert torch.equal(t0[..., :-1, :], t1[..., :-1, :])
    assert not torch.allclose(t0[..., -1, :], t1[..., -1, :])

    map_id = torch.tensor([0, 1])
    assert backbone.flow_matching_loss(z, state, slot, map_id)[0]["loss_total"].isfinite()
    # cfg_scale > 1 exercises the guided path, which must repeat map_id with the batch and
    # whose caches are doubled under guidance.
    z_out, s_out = backbone.sample_streaming(
        slot,
        z,
        state,
        n_context=2,
        teacher_video=False,
        teacher_state=True,
        n_steps=2,
        schedule_type="linear",
        cfg_scale=2.0,
        map_id=map_id,
    )
    assert z_out.shape == z.shape and z_out.isfinite().all() and s_out.isfinite().all()


def test_flow_space_loads_stats(tmp_path):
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

    # The flow space owns the whitening, so the stats land on it rather than on a separate
    # input-side normalizer -- there is no second normalizer to load them into.
    backbone = tiny_backbone(stats_path=str(path), normalization="std")
    assert not hasattr(backbone, "normalizer")
    assert not torch.equal(backbone.state_flow.scale, torch.ones(backbone.spec.dim))
    # Flags are mapped {0, 1} -> {-1, +1} rather than z-scored: a flag that is almost always 0
    # has a tiny sigma, and dividing by it would send the rare 1s to enormous values.
    flags = backbone.spec.flag_indices()
    assert torch.equal(backbone.state_flow.scale[flags], torch.full((len(flags),), 0.5))
    assert torch.equal(backbone.state_flow.center[flags], torch.full((len(flags),), 0.5))


def test_entity_columns_partition_the_state():
    # Every state column must land in exactly one entity token -- otherwise a field
    # silently goes missing.
    backbone = tiny_backbone()
    tokenizer = backbone.state_tokenizer
    columns = torch.cat([tokenizer.car_columns.reshape(-1), tokenizer.env_columns]).sort().values
    assert torch.equal(columns, torch.arange(backbone.spec.dim))
    assert sum(tokenizer.env_widths) == tokenizer.env_columns.shape[0]


def test_state_tokens_are_per_entity():
    backbone, _, state, slot = make_inputs()
    tau_tokens = torch.zeros(2, 6, 1, backbone.config.state_dim_hidden)
    tokens = backbone.state_tokenizer(state, slot, tau_tokens)
    # The game group, the ball, and one token per car slot.
    assert tokens.shape == (2, 6, 2 + backbone.config.n_players, backbone.config.state_dim_hidden)

    # The ego marker moves with the slot, so the same state renders differently per camera.
    other = backbone.state_tokenizer(state, (slot + 1) % 4, tau_tokens)
    assert not torch.allclose(tokens, other)


def test_the_state_is_not_renormalized_on_the_input_side():
    # The state arrives already whitened, because that is the space the noise was added in.
    # Normalizing again here would put the noise on a different scale than the target.
    backbone = tiny_backbone()
    tau_tokens = torch.zeros(2, 3, 1, backbone.config.state_dim_hidden)
    s = torch.randn(2, 3, backbone.spec.dim)
    # The tokenizer slices the state it is handed; nothing rescales it on the way in, and the
    # only normalizer in the model is the flow space's, which owns the target convention.
    assert not hasattr(backbone, "normalizer")
    scaled = backbone.state_tokenizer(
        s * 2, slot=torch.zeros(2, dtype=torch.long), tau_tokens=tau_tokens
    )
    plain = backbone.state_tokenizer(
        s, slot=torch.zeros(2, dtype=torch.long), tau_tokens=tau_tokens
    )
    assert not torch.allclose(scaled, plain)


def test_relative_tokens_carry_two_vectors_per_entity():
    relative = tiny_backbone(state_representation="relative", state_anchor=True).state_tokenizer
    absolute = tiny_backbone().state_tokenizer
    for rel, abs_ in zip(relative.env_encoders, absolute.env_encoders):
        assert rel.in_features == 2 * abs_.in_features
    assert relative.car_encoder.in_features == 2 * absolute.car_encoder.in_features
    # ... and the same token count: the anchor widens each entity's input, not the entity set.
    assert relative.n_entities == absolute.n_entities


def test_relative_forward_needs_an_anchor():
    backbone, z, raw, slot = relative_inputs()
    s_1, anchor = backbone.state_flow.encode_clip(raw)
    tau = torch.rand(z.shape[:2])
    with pytest.raises(AssertionError, match="anchor"):
        backbone(z, s_1, slot, tau, tau)
    v_video, v_state = backbone(z, s_1, slot, tau, tau, anchor=anchor)
    assert v_video.shape == z.shape and v_state.shape == raw.shape


def test_the_anchor_reaches_the_video_stream():
    # A step says how fast things move, never where they are, so the anchor is the only place
    # either stream can read a position off. Without it there is nothing to render from.
    backbone, z, raw, slot = relative_inputs()
    randomize_output_layers(backbone, seed=22)
    s_1, anchor = backbone.state_flow.encode_clip(raw)
    tau = torch.full(z.shape[:2], 0.5)
    ref_video, ref_state = backbone(z, s_1, slot, tau, tau, anchor=anchor)
    moved_video, moved_state = backbone(z, s_1, slot, tau, tau, anchor=anchor + 1.0)
    assert not torch.allclose(moved_video, ref_video)
    assert not torch.allclose(moved_state, ref_state)


def test_relative_state_loss_skips_the_opening_frame():
    # The first frame of a relative clip has no previous frame, so its target is the constant
    # zero step -- irreducible error the head cannot tell apart from a real target.
    backbone, z, raw, slot = relative_inputs(b=4, t=4, mode_weights=(0.0, 1.0, 0.0))
    torch.manual_seed(7)
    losses, per_frame = backbone.flow_matching_loss(z, raw, slot)
    assert not per_frame.scored_state[:, 0].any()
    assert per_frame.scored_state[:, 1:].all()
    assert torch.allclose(
        per_frame.err_state[per_frame.scored_state].mean(), losses["loss_state"], atol=1e-6
    )


def test_relative_rollout_steps_off_what_it_last_emitted():
    # Every generated frame is its predicted step added onto the previous emitted state, so
    # shifting the last prompt frame carries the whole generated trajectory with it. That is
    # also why an error in a relative rollout is an offset that never comes back.
    backbone, z, raw, slot = relative_inputs()
    column = backbone.spec.field_names.index("ball.velocity.x")
    kwargs = {
        "n_context": 2,
        "teacher_video": True,
        "teacher_state": False,
        "n_steps": 3,
        "schedule_type": "linear",
    }

    # The state head is at its zero init, so the steps are the same draws either way and only
    # the frame they are added to differs.
    torch.manual_seed(5)
    base = backbone.sample_streaming(slot, z, raw, **kwargs)[1]
    shifted_raw = raw.clone()
    shifted_raw[:, 1, column] += 10.0
    torch.manual_seed(5)
    shifted = backbone.sample_streaming(slot, z, shifted_raw, **kwargs)[1]

    assert torch.allclose(shifted[:, 2:, column], base[:, 2:, column] + 10.0, atol=1e-4)


def test_an_anchored_absolute_space_widens_the_same_way_relative_does():
    anchored = tiny_backbone(state_anchor=True).state_tokenizer
    absolute = tiny_backbone().state_tokenizer
    for anc, abs_ in zip(anchored.env_encoders, absolute.env_encoders):
        assert anc.in_features == 2 * abs_.in_features
    assert anchored.car_encoder.in_features == 2 * absolute.car_encoder.in_features
    assert anchored.n_entities == absolute.n_entities
    # The two axes are independent: `relative` does not imply an anchor, and asking for one does
    # not change what the stream flow-matches.
    unanchored_relative = tiny_backbone(state_representation="relative", state_anchor=False)
    assert not unanchored_relative.state_flow.anchored
    raw = torch.randn(2, 3, unanchored_relative.spec.dim)
    assert unanchored_relative.state_flow.encode_clip(raw)[1] is None
    assert not tiny_backbone(state_anchor=True).state_flow.relative


def test_the_absolute_anchor_reaches_both_streams():
    backbone, z, raw, slot = anchored_inputs()
    randomize_output_layers(backbone, seed=27)
    s_1, anchor = backbone.state_flow.encode_clip(raw)
    tau = torch.full(z.shape[:2], 0.5)
    ref_video, ref_state = backbone(z, s_1, slot, tau, tau, anchor=anchor)
    moved_video, moved_state = backbone(z, s_1, slot, tau, tau, anchor=anchor + 1.0)
    assert not torch.allclose(moved_video, ref_video)
    assert not torch.allclose(moved_state, ref_state)


@pytest.mark.parametrize("dropout,masked", [(0.0, False), (1.0, True)])
def test_anchor_dropout_masks_whole_clips(dropout, masked):
    backbone, _, raw, _ = anchored_inputs(b=8, state_anchor_dropout=dropout)
    _, anchor = backbone.state_flow.encode_clip(raw)
    dropped = backbone.drop_anchors(anchor)
    assert torch.equal(dropped, torch.zeros_like(anchor) if masked else anchor)

    # At an intermediate rate a clip is masked entirely or not at all: the anchor is per-frame
    # conditioning that temporal attention then mixes, so only a wholly anchored clip is the
    # condition a rollout runs in.
    backbone.config.state_anchor_dropout = 0.5
    torch.manual_seed(3)
    dropped = backbone.drop_anchors(anchor)
    per_clip = (dropped == 0).flatten(1).all(-1)
    assert per_clip.any() and not per_clip.all()
    assert torch.equal(dropped[~per_clip], anchor[~per_clip])


def test_the_default_dropout_leaves_anchors_alone():
    # A relative stream has no working regime without its anchor, so the rate defaults to 0 --
    # dropout is a property of the anchor being optional, not of the representation.
    backbone, _, raw, _ = relative_inputs(b=8)
    assert backbone.config.state_anchor_dropout == 0.0
    _, anchor = backbone.state_flow.encode_clip(raw)
    assert torch.equal(backbone.drop_anchors(anchor), anchor)


def test_the_anchored_absolute_state_loss_keeps_the_opening_frame():
    # Unlike a relative clip, whose opening step is the constant zero, an anchored absolute clip
    # opens on a real target -- it is the anchor that is masked there, not the loss.
    backbone, z, raw, slot = anchored_inputs(b=4, t=4, mode_weights=(0.0, 1.0, 0.0))
    torch.manual_seed(7)
    _, per_frame = backbone.flow_matching_loss(z, raw, slot)
    assert per_frame.scored_state.all()


def test_anchored_absolute_rollout_conditions_on_what_it_emitted():
    # The rollout anchors on the state it last emitted, not on the truth -- otherwise the metrics
    # would be reading a teacher-forced past. Shifting the last prompt frame is the only way that
    # past can differ while the sampling draws stay identical.
    backbone, z, raw, slot = anchored_inputs()
    randomize_output_layers(backbone, seed=29)
    column = backbone.spec.field_names.index("ball.velocity.x")
    kwargs = {
        "n_context": 2,
        "teacher_video": True,
        "teacher_state": False,
        "n_steps": 3,
        "schedule_type": "linear",
    }
    torch.manual_seed(5)
    base = backbone.sample_streaming(slot, z, raw, **kwargs)[1]
    shifted_raw = raw.clone()
    shifted_raw[:, 1, column] += 10.0
    torch.manual_seed(5)
    shifted = backbone.sample_streaming(slot, z, shifted_raw, **kwargs)[1]
    assert not torch.allclose(shifted[:, 2:], base[:, 2:])


# --- action conditioning ---


ACTION_KEYS = ["W", "A", "S", "D", "Q", "E", "Space"]


def action_config() -> ActionConfig:
    # source_fps == target_fps: this dataset exports one action step per video frame.
    return ActionConfig(valid_keys=ACTION_KEYS, source_fps=20, target_fps=20)


def make_actions(b: int, t: int, seed: int = 0) -> ActionTensors:
    g = torch.Generator().manual_seed(seed)
    actions = ActionTensors(action_config(), batch_size=b)
    actions.key_presses = torch.randint(
        0, 2, (b, t, len(ACTION_KEYS)), dtype=torch.int32, generator=g
    )
    actions.mouse_movements = torch.randn(b, t, 2, generator=g)
    return actions


def action_inputs(b: int = 2, t: int = 6, seed: int = 0, **overrides):
    """An action-conditioned backbone, clean latents, a whitened state, slots, and actions.

    Action dropout is off by default: it fires per call in training mode, so two encodes of the
    same actions would differ and nothing below could be compared.
    """
    defaults = {
        "action_conditioning": "ego",
        "actions": action_config(),
        "dropout_action_prob": 0.0,
    }
    backbone, z_1, state, slot = make_inputs(b=b, t=t, seed=seed, **{**defaults, **overrides})
    return backbone, z_1, state, slot, make_actions(b, t, seed=seed + 1)


def test_actions_reach_both_streams():
    backbone, z_1, state, slot, actions = action_inputs()
    randomize_output_layers(backbone, seed=11)
    tau = torch.full(z_1.shape[:2], 0.5)
    a = backbone.encode_actions(actions, z_1.shape[1])
    assert a.shape == (z_1.shape[0], z_1.shape[1], backbone.config.hidden_dim)

    ref_video, ref_state = backbone(z_1, state, slot, tau, tau, action_cond=a)
    other = backbone.encode_actions(make_actions(*z_1.shape[:2], seed=99), z_1.shape[1])
    out_video, out_state = backbone(z_1, state, slot, tau, tau, action_cond=other)
    assert not torch.allclose(out_video, ref_video)
    assert not torch.allclose(out_state, ref_state)


def test_a_frame_sees_the_action_that_produced_it():
    # The action recorded during frame k conditions frame k + 1, never frame k: the convention
    # the video world model uses, and the only one a rollout can serve, since it has to know
    # what was pressed before it draws what follows.
    backbone, z_1, state, slot, actions = action_inputs(t=6)
    randomize_output_layers(backbone, seed=12)
    # At the default init the action path is a chain of std-0.02 layers, and what reaches the
    # state stream sits at float rounding.
    for module in [*backbone.action_encoder.modules(), backbone.action_to_state]:
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(module.weight, std=0.5)
    tau = torch.full(z_1.shape[:2], 0.5)
    t = z_1.shape[1]
    ref_video, ref_state = backbone(
        z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(actions, t)
    )

    k = 3
    perturbed = actions.clone()
    perturbed.key_presses[:, k] = 1 - perturbed.key_presses[:, k]
    perturbed.mouse_movements[:, k] += 5.0
    out_video, out_state = backbone(
        z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(perturbed, t)
    )

    assert torch.allclose(out_video[:, : k + 1], ref_video[:, : k + 1], atol=1e-5)
    assert torch.allclose(out_state[:, : k + 1], ref_state[:, : k + 1], atol=1e-5)
    assert not torch.allclose(out_video[:, k + 1 :], ref_video[:, k + 1 :])
    assert not torch.allclose(out_state[:, k + 1 :], ref_state[:, k + 1 :])


def test_the_last_action_is_never_read():
    # Frame t - 1 is the last one, so the input recorded during it produces a frame outside the
    # clip. Perturbing it must change nothing.
    backbone, z_1, state, slot, actions = action_inputs()
    randomize_output_layers(backbone, seed=13)
    t = z_1.shape[1]
    tau = torch.full(z_1.shape[:2], 0.5)
    ref = backbone(z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(actions, t))

    perturbed = actions.clone()
    perturbed.key_presses[:, -1] = 1 - perturbed.key_presses[:, -1]
    out = backbone(z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(perturbed, t))
    assert torch.allclose(out[0], ref[0], atol=1e-6)
    assert torch.allclose(out[1], ref[1], atol=1e-6)


def test_action_dropout_fires_only_in_training():
    backbone, z_1, _state, _slot, actions = action_inputs(dropout_action_prob=1.0)
    t = z_1.shape[1]
    torch.manual_seed(0)
    dropped = backbone.encode_actions(actions, t)
    # At p = 1 every clip loses both streams, so the conditioning no longer depends on the keys.
    assert torch.allclose(dropped, backbone.encode_actions(make_actions(2, t, seed=5), t))

    backbone.eval()
    kept = backbone.encode_actions(actions, t)
    assert not torch.allclose(kept, dropped)
    assert torch.allclose(kept, backbone.encode_actions(actions, t))


def test_actions_are_required_when_conditioning_on_them():
    backbone, z_1, state, slot, _ = action_inputs()
    with pytest.raises(AssertionError, match="action-conditioned"):
        backbone.flow_matching_loss(z_1, state, slot)[0]


def test_action_conditioning_needs_an_action_config():
    with pytest.raises(AssertionError, match="action config"):
        tiny_backbone(action_conditioning="ego")


def test_actions_are_ignored_without_conditioning():
    # The default arm has no action encoder at all, so nothing reads what it is handed.
    backbone, z_1, _, _ = make_inputs()
    assert backbone.encode_actions(make_actions(*z_1.shape[:2]), z_1.shape[1]) is None
    assert backbone.action_encoder is None


def test_actions_change_a_rollout():
    torch.manual_seed(0)  # the backbone's init: the test must not depend on the tests before it
    backbone, z, state, slot, actions = action_inputs(t=5)
    randomize_output_layers(backbone, seed=16)

    def roll(actions: ActionTensors):
        torch.manual_seed(0)
        return backbone.sample_streaming(
            slot,
            z,
            state,
            n_context=2,
            teacher_video=False,
            teacher_state=False,
            n_steps=3,
            schedule_type="linear",
            actions=actions,
        )

    z_a, s_a = roll(actions)
    z_b, s_b = roll(make_actions(*z.shape[:2], seed=77))
    assert not torch.allclose(z_a, z_b)
    assert not torch.allclose(s_a, s_b)


# --- rollout decode ---


class _FakeRenderer:
    """Enough of `DualStreamModel` for `sample_rollout_streaming`'s decode bookkeeping.

    The codec stands in as "decode latent v to a frame of constant value v", which makes the
    decoded video readable straight off the latents whichever path produced it.
    """

    def __init__(self, t_total: int, latent_of_frame, temporal_downsampling: int = 1):
        self.latent_of_frame = latent_of_frame
        self.temporal_downsampling = temporal_downsampling
        self.decode_calls: list[int] = []

        class _Backbone:
            @staticmethod
            def stream(slot, z, states, t_ctx, **kwargs):
                for t in range(t_ctx, t_total):
                    yield latent_of_frame(t), states[:, t : t + 1] + 100.0

        self.backbone = _Backbone()

    def encode_frames(self, video):
        return torch.cat([self.latent_of_frame(t) for t in range(video.shape[1])], dim=1)

    def latent_rate(self, states):
        return DualStreamModel.latent_rate(self, states)

    def _n_latent_frames(self, n_video_frames):
        return DualStreamModel._n_latent_frames(self, n_video_frames)

    def _decode_latents(self, z):
        # Each latent decodes to `temporal_downsampling` frames of its constant value.
        self.decode_calls.append(z.shape[1])
        frames = z.mean(dim=(2, 3)).repeat_interleave(self.temporal_downsampling, dim=1)
        return frames.view(z.shape[0], frames.shape[1], 1, 1, 1).expand(-1, -1, 3, 2, 2)

    def _stream_kwargs(self, n_steps, cfg_scale=None):
        return {}


def _run_rollout(decoder_context):
    t_ctx, t_total = 3, 9
    renderer = _FakeRenderer(t_total, lambda t: torch.full((1, 1, 4, 8), float(t)))
    video, states = DualStreamModel.sample_rollout_streaming(
        renderer,
        context_video=torch.zeros(1, t_ctx, 3, 2, 2, dtype=torch.uint8),
        states=torch.zeros(1, t_total, 5),
        slot=torch.zeros(1, dtype=torch.long),
        mode="predict_joint",
        decoder_context=decoder_context,
    )
    return renderer, video, states


def test_whole_sequence_decode_matches_the_per_frame_one():
    streamed, streamed_video, streamed_states = _run_rollout(decoder_context=4)
    whole, whole_video, whole_states = _run_rollout(decoder_context=None)

    assert torch.equal(streamed_video, whole_video)
    assert torch.equal(streamed_states, whole_states)
    # Frame t decodes to the constant t, context frames included.
    assert whole_video[0, :, 0, 0, 0].tolist() == [float(t) for t in range(9)]
    # One decode of the prompt plus one per generated frame, against one call for everything.
    assert streamed.decode_calls == [3, 4, 4, 4, 4, 4, 4]
    assert whole.decode_calls == [9]


def test_rollout_can_skip_the_decode_entirely():
    for decoder_context in (4, None):
        t_ctx, t_total = 3, 6
        renderer = _FakeRenderer(t_total, lambda t: torch.full((1, 1, 4, 8), float(t)))
        video, states = DualStreamModel.sample_rollout_streaming(
            renderer,
            context_video=torch.zeros(1, t_ctx, 3, 2, 2, dtype=torch.uint8),
            states=torch.zeros(1, t_total, 5),
            slot=torch.zeros(1, dtype=torch.long),
            mode="predict_joint",
            decoder_context=decoder_context,
            decode_video=False,
        )
        assert video.numel() == 0
        assert renderer.decode_calls == []
        assert states.shape == (1, t_total, 5)


def test_downsampled_rollout_runs_the_states_at_the_latent_rate():
    """With a codec that folds two video frames into a latent, the prompt and the states are
    counted in latent frames and the decoded video comes back at the video rate."""
    t_ctx_video, t_total_video = 4, 12
    for decoder_context in (3, None):
        renderer = _FakeRenderer(
            t_total_video // 2,
            lambda t: torch.full((1, 1, 4, 8), float(t)),
            temporal_downsampling=2,
        )
        states = torch.arange(t_total_video, dtype=torch.float32).view(1, -1, 1).expand(-1, -1, 5)
        video, out_states = DualStreamModel.sample_rollout_streaming(
            renderer,
            context_video=torch.zeros(1, t_ctx_video, 3, 2, 2, dtype=torch.uint8),
            states=states,
            slot=torch.zeros(1, dtype=torch.long),
            mode="predict_joint",
            decoder_context=decoder_context,
        )
        assert video.shape[1] == t_total_video
        # Latent t decodes to two frames of the constant t.
        assert video[0, :, 0, 0, 0].tolist() == [float(t // 2) for t in range(t_total_video)]
        # One state per latent: the prompt's are the truth at the even video frames, the rest
        # are the fake's "generated" ones (truth + 100).
        assert out_states.shape == (1, t_total_video // 2, 5)
        assert out_states[0, :2, 0].tolist() == [0.0, 2.0]
        assert out_states[0, 2:, 0].tolist() == [104.0, 106.0, 108.0, 110.0]

    with pytest.raises(AssertionError, match="whole latent frames"):
        DualStreamModel.sample_rollout_streaming(
            renderer,
            context_video=torch.zeros(1, 3, 3, 2, 2, dtype=torch.uint8),
            states=states,
            slot=torch.zeros(1, dtype=torch.long),
        )


def downsampled_action_inputs(b: int = 2, t: int = 4, seed: int = 0):
    """An action-conditioned backbone on a 2x downsampling codec: `t` latent frames, a state per
    latent frame, and 2t action steps at the video rate."""
    g = torch.Generator().manual_seed(seed)
    backbone = DualStreamBackbone(
        tiny_config(action_conditioning="ego", actions=action_config(), dropout_action_prob=0.0),
        latent_dim=8,
        latent_height=3,
        latent_width=4,
        temporal_downsampling=2,
    )
    z_1 = torch.randn(b, t, backbone.n_tokens, backbone.latent_dim, generator=g)
    state = torch.randn(b, t, backbone.spec.dim, generator=g)
    slot = torch.arange(b) % 4
    return backbone, z_1, state, slot, make_actions(b, 2 * t, seed=seed + 1)


def test_downsampled_actions_are_pooled_per_latent_frame():
    backbone, z_1, _state, _slot, actions = downsampled_action_inputs()
    t = z_1.shape[1]
    cond = backbone.encode_actions(actions, t)
    assert cond.shape == (2, t, backbone.config.hidden_dim)
    with pytest.raises(AssertionError, match="action steps for"):
        backbone.encode_actions(actions.slice_time(0, t), t)


def test_downsampled_latent_sees_the_actions_that_produced_its_frames():
    # Latent k covers video frames 2k and 2k + 1, produced by the steps recorded during frames
    # 2k - 1 and 2k. Perturbing step 2k - 1 must reach latent k and nothing before it; the last
    # step of the clip produces a frame outside it and is never read.
    backbone, z_1, state, slot, actions = downsampled_action_inputs()
    randomize_output_layers(backbone, seed=21)
    t = z_1.shape[1]
    tau = torch.full(z_1.shape[:2], 0.5)
    ref = backbone(z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(actions, t))

    k = 2
    for step in (2 * k - 1, 2 * k):
        perturbed = actions.clone()
        perturbed.mouse_movements[:, step] += 5.0
        out = backbone(
            z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(perturbed, t)
        )
        assert torch.allclose(out[0][:, :k], ref[0][:, :k], atol=1e-5)
        assert not torch.allclose(out[0][:, k:], ref[0][:, k:])

    perturbed = actions.clone()
    perturbed.mouse_movements[:, -1] += 5.0
    out = backbone(z_1, state, slot, tau, tau, action_cond=backbone.encode_actions(perturbed, t))
    assert torch.allclose(out[0], ref[0], atol=1e-6)
    assert torch.allclose(out[1], ref[1], atol=1e-6)


def test_downsampled_rope_runs_at_the_latent_rate():
    backbone = DualStreamBackbone(
        tiny_config(fps=20), latent_dim=8, latent_height=3, latent_width=4, temporal_downsampling=2
    )
    plain = DualStreamBackbone(tiny_config(fps=10), latent_dim=8, latent_height=3, latent_width=4)
    assert torch.equal(backbone.temporal_rope(4, "cpu")[0], plain.temporal_rope(4, "cpu")[0])
    with pytest.raises(AssertionError, match="does not divide"):
        DualStreamBackbone(
            tiny_config(fps=15),
            latent_dim=8,
            latent_height=3,
            latent_width=4,
            temporal_downsampling=2,
        )


def test_precomputed_latents_bypass_the_codec():
    """A batch carrying `latents` never reaches the codec, and lands in the same normalized
    token layout the encoder path produces."""
    b, t, c, h, w = 2, 4, 8, 3, 4
    calls = {}

    class _Backbone:
        @staticmethod
        def flow_matching_loss(z_1, states, slot, map_id, actions, *_presence):
            calls["z_1"] = z_1
            return {"loss_total": z_1.sum()}, None

    class _Model:
        backbone = _Backbone()
        latent_mean, latent_std = torch.tensor(0.5), torch.tensor(2.0)
        temporal_downsampling = 2
        normalize_latents = DualStreamModel.normalize_latents
        latent_rate = DualStreamModel.latent_rate

        def encode_frames(self, video):
            raise AssertionError("the codec must not run when latents are given")

    batch = Batch()
    batch.latents = torch.randn(b, t, c, h, w).to(torch.bfloat16)
    batch.physical_states = torch.randn(b, 2 * t, 5)
    batch.slot = torch.zeros(b, dtype=torch.long)
    DualStreamModel.losses_with_per_frame(_Model(), batch)
    z_1 = calls["z_1"]
    assert z_1.shape == (b, t, h * w, c) and z_1.dtype == torch.float32
    expected = (batch.latents.float() - 0.5) / 2.0
    assert torch.allclose(z_1[:, :, 0], expected[:, :, :, 0, 0])


def test_gpu_resize_matches_the_loader_side_one():
    from data.unified_dataset import resize_frames

    class _Model:
        frame_size = (6, 8)
        resize_video = DualStreamModel.resize_video
        preprocess_batch = DualStreamModel.preprocess_batch

    video = torch.randint(0, 255, (2, 3, 3, 12, 20), dtype=torch.uint8)
    out = _Model().resize_video(video)
    assert out.shape == (2, 3, 3, 6, 8) and out.dtype == torch.uint8
    expected = torch.stack([resize_frames(clip, 6, 8) for clip in video])
    assert (out.int() - expected.int()).abs().max() <= 1

    batch = Batch()
    batch.video = out
    assert _Model().preprocess_batch(batch).video is out  # already at size: untouched
    batch.video = None
    assert _Model().preprocess_batch(batch).video is None  # a latents batch has no video


def spread_locations(backbone: DualStreamBackbone, raw: torch.Tensor) -> torch.Tensor:
    """`raw` with its location columns scaled to arena distances, where the phases turn."""
    columns = [i for i, name in enumerate(backbone.spec.field_names) if ".location." in name]
    raw = raw.clone()
    raw[..., columns] *= 1000.0
    return raw


def test_anchor_position_rope_needs_an_anchor():
    with pytest.raises(AssertionError, match="anchor"):
        tiny_backbone(state_anchor_position_rope=True)


def test_anchor_position_rope_rotates_by_the_previous_locations():
    # Relative, whose anchor is unclipped: an absolute anchor clips the locations it carries.
    backbone, _, raw, _ = relative_inputs(state_anchor_position_rope=True)
    raw = spread_locations(backbone, raw)
    _, anchor = backbone.state_flow.encode_clip(raw)
    cos, sin = backbone.anchor_rotary(anchor)
    names = backbone.spec.field_names
    ball = [names.index(f"ball.location.{c}") for c in "xyz"]
    ref_cos, ref_sin = backbone.anchor_rope(raw[:, :-1, ball])
    # Token 1 is the ball; frame t's rotation is frame t - 1's location.
    assert torch.allclose(cos[:, 1:, 1], ref_cos, atol=1e-5)
    assert torch.allclose(sin[:, 1:, 1], ref_sin, atol=1e-5)
    # The game token has no location and never turns.
    assert torch.equal(cos[:, :, 0], torch.ones_like(cos[:, :, 0]))


def test_a_zeroed_anchor_does_not_rotate():
    backbone, _, raw, _ = anchored_inputs(state_anchor_position_rope=True)
    raw = spread_locations(backbone, raw)
    _, anchor = backbone.state_flow.encode_clip(raw)
    cos, sin = backbone.anchor_rotary(anchor)
    # An absolute clip's first frame has no past, and a dropped clip has none anywhere.
    assert torch.equal(cos[:, 0], torch.ones_like(cos[:, 0]))
    assert torch.equal(sin[:, 0], torch.zeros_like(sin[:, 0]))
    cos, sin = backbone.anchor_rotary(torch.zeros_like(anchor))
    assert torch.equal(cos, torch.ones_like(cos)) and torch.equal(sin, torch.zeros_like(sin))


def test_anchor_position_rope_reaches_the_video_stream():
    backbone, z, raw, slot = anchored_inputs(state_anchor_position_rope=True)
    randomize_output_layers(backbone, seed=31)
    raw = spread_locations(backbone, raw)
    s_1, anchor = backbone.state_flow.encode_clip(raw)
    tau = torch.full(z.shape[:2], 0.5)
    rotated, _ = backbone(z, s_1, slot, tau, tau, anchor=anchor)
    rope, backbone.anchor_rope = backbone.anchor_rope, None
    plain, _ = backbone(z, s_1, slot, tau, tau, anchor=anchor)
    assert not torch.allclose(rotated, plain)
    backbone.anchor_rope = rope
    zero = torch.zeros_like(anchor)
    rotated, _ = backbone(z, s_1, slot, tau, tau, anchor=zero)
    backbone.anchor_rope = None
    plain, _ = backbone(z, s_1, slot, tau, tau, anchor=zero)
    assert torch.allclose(rotated, plain, atol=1e-6)


# --- the blind inverse-renderer read-out (the uncertainty probe) ---

BLIND = {
    "n_context": 2,
    "teacher_video": True,
    "teacher_state": False,
    "n_steps": 3,
    "schedule_type": "linear",
    "blind_state": True,
}


@pytest.mark.parametrize("anchored", [False, True])
def test_a_blind_readout_never_sees_the_true_states(anchored):
    # Nothing about any frame's true state may reach a blind read-out: perturbing every input
    # state, prompt included, must leave the sampled states untouched at the same seed.
    if anchored:
        backbone, z, raw, slot = anchored_inputs(state_anchor_dropout=0.5)
    else:
        backbone, z, state, slot = make_inputs()
        raw = backbone.state_flow.decode(state)
    randomize_output_layers(backbone, seed=41)
    torch.manual_seed(3)
    base = backbone.sample_streaming(slot, z, raw, **BLIND)[1]
    torch.manual_seed(3)
    moved = backbone.sample_streaming(slot, z, raw + 5.0, **BLIND)[1]
    assert torch.equal(base[:, 2:], moved[:, 2:])
    # ... while a sighted read-out does depend on them.
    sighted = {**BLIND, "blind_state": False}
    torch.manual_seed(3)
    base = backbone.sample_streaming(slot, z, raw, **sighted)[1]
    torch.manual_seed(3)
    moved = backbone.sample_streaming(slot, z, raw + 5.0, **sighted)[1]
    assert not torch.allclose(base[:, 2:], moved[:, 2:])


def test_a_blind_readout_still_reads_the_pixels():
    backbone, z, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=42)
    raw = backbone.state_flow.decode(state)
    torch.manual_seed(3)
    base = backbone.sample_streaming(slot, z, raw, **BLIND)[1]
    torch.manual_seed(3)
    other = backbone.sample_streaming(slot, z + 1.0, raw, **BLIND)[1]
    assert not torch.allclose(base[:, 2:], other[:, 2:])


@pytest.mark.parametrize(
    "inputs,overrides,match",
    [
        (relative_inputs, {}, "relative"),
        (anchored_inputs, {}, "anchor"),
    ],
)
def test_a_blind_readout_rejects_streams_that_need_their_past(inputs, overrides, match):
    backbone, z, raw, slot = inputs(**overrides)
    with pytest.raises(AssertionError, match=match):
        next(backbone.stream(slot, z, raw, **BLIND))


def test_a_blind_readout_cannot_hide_a_teacher_forced_state():
    backbone, z, state, slot = make_inputs()
    kwargs = {**BLIND, "teacher_video": False, "teacher_state": True}
    with pytest.raises(AssertionError, match="hidden"):
        next(backbone.stream(slot, z, state, **kwargs))


# --- mixed modality: a stream a sample does not carry -----------------------------------------


def test_presence_flags_all_true_reproduce_the_paired_loss():
    backbone, z_1, state, slot = make_inputs()
    randomize_output_layers(backbone, seed=51)
    raw = backbone.state_flow.decode(state)
    present = torch.ones(z_1.shape[0], dtype=torch.bool)
    torch.manual_seed(0)
    base = backbone.flow_matching_loss(z_1, raw, slot)[0]
    torch.manual_seed(0)
    flagged = backbone.flow_matching_loss(z_1, raw, slot, has_video=present, has_state=present)[0]
    for key in ("loss_total", "loss_video", "loss_state"):
        assert torch.equal(base[key], flagged[key]), key


@pytest.mark.parametrize("stream", ["video", "state"])
def test_an_absent_stream_is_neither_scored_nor_read(stream):
    # Sample 1's `stream` is a placeholder: whatever it holds must not move any loss, since the
    # model pins it to tau = 0 (pure noise in) and drops it from its own loss. Joint mode only,
    # so the present sample is noised in both streams.
    backbone, z_1, state, slot = make_inputs(mode_weights=(0.0, 0.0, 1.0))
    randomize_output_layers(backbone, seed=52)
    raw = backbone.state_flow.decode(state)
    flags = {f"has_{stream}": torch.tensor([True, False])}
    z_other, raw_other = z_1.clone(), raw.clone()
    if stream == "video":
        z_other[1] += 3.0
    else:
        raw_other[1] += 3.0
    torch.manual_seed(0)
    base, per_frame = backbone.flow_matching_loss(z_1, raw, slot, **flags)
    torch.manual_seed(0)
    moved = backbone.flow_matching_loss(z_other, raw_other, slot, **flags)[0]
    for key in ("loss_total", "loss_video", "loss_state"):
        assert torch.allclose(base[key], moved[key]), key
    scored = per_frame.streams()[stream][2]
    assert not scored[1].any() and scored[0].any()
    assert (per_frame.streams()[stream][0][1] == 0).all(), "an absent stream sits at tau = 0"


@pytest.mark.parametrize("noise_level", [0.0, None])
def test_a_state_only_rollout_never_reads_the_video(noise_level):
    # rlsynth has no camera: the video stream sits at tau = 0 throughout, so whatever `z` holds
    # (here, two different clips) must not reach the states.
    backbone, z, state, slot = make_inputs(mode_weights=(0.0, 0.0, 1.0))
    randomize_output_layers(backbone, seed=61)
    raw = backbone.state_flow.decode(state)
    kwargs = {
        "n_context": 2,
        "teacher_video": False,
        "teacher_state": False,
        "n_steps": 3,
        "schedule_type": "linear",
        "absent_video": True,
        "noise_level": noise_level,
        "state_noise_level": noise_level,
    }
    torch.manual_seed(7)
    base = backbone.sample_streaming(slot, z, raw, **kwargs)[1]
    torch.manual_seed(7)
    other = backbone.sample_streaming(slot, z + 5.0, raw, **kwargs)[1]
    assert torch.equal(base, other)
    # ... and it is still a rollout of the state.
    assert not torch.allclose(base[:, 2:], raw[:, 2:])
    with pytest.raises(AssertionError, match="absent"):
        next(backbone.stream(slot, z, raw, **{**kwargs, "teacher_video": True}))


def test_anchor_noise_is_training_only_and_spares_flags():
    backbone, _, raw, _ = relative_inputs(state_anchor_noise=0.5)
    _, anchor = backbone.state_flow.encode_clip(raw)
    backbone.train()
    noised = backbone.noise_anchors(anchor)
    flags = backbone.state_flow.flag_mask
    assert not torch.equal(noised[..., ~flags], anchor[..., ~flags])
    torch.testing.assert_close(noised[..., flags], anchor[..., flags])
    backbone.eval()
    assert backbone.noise_anchors(anchor) is anchor
    clean, _, raw2, _ = relative_inputs()
    _, anchor2 = clean.state_flow.encode_clip(raw2)
    assert clean.train().noise_anchors(anchor2) is anchor2


# --- self-forcing (training.self_forcing, mode `context`) ---

from training.self_forcing import ContextSplit, SelfForcingConfig  # noqa: E402

SF_STREAM = {
    "n_steps": 3,
    "schedule_type": "linear",
    "cfg_scale": 1.0,
    "noise_level": 0.0,
    "state_noise_level": 0.3,
}


@pytest.mark.parametrize("variant", ["absolute", "relative", "actions"])
def test_self_forced_history_rewrites_only_the_rollout(variant):
    backbone, z, raw, slot, kwargs = ROLLOUT_VARIANTS[variant]()
    randomize_output_layers(backbone, seed=3)
    cfg = SelfForcingConfig(steps=2, prob=1.0, min_prompt=1, min_targets=1)
    torch.manual_seed(0)
    z_sf, s_sf, split = backbone.self_forced_history(z, raw, slot, cfg, SF_STREAM, **kwargs)
    p = int(split.prompt[0])
    assert split.cache_noise == (0.0, 0.3)
    assert torch.equal(z_sf[:, :p], z[:, :p]) and torch.equal(z_sf[:, p + 2 :], z[:, p + 2 :])
    assert torch.equal(s_sf[:, :p], raw[:, :p]) and torch.equal(s_sf[:, p + 2 :], raw[:, p + 2 :])
    assert not torch.equal(z_sf[:, p : p + 2], z[:, p : p + 2])
    assert z_sf.isfinite().all() and s_sf.isfinite().all() and z_sf.shape == z.shape
    # The rollout is the serving loop's: the same draw from stream() gives the same frames.
    torch.manual_seed(0)
    torch.randint(1, 2, (1,))  # sample_split's prompt draw ...
    torch.rand(z.shape[0])  # ... and its forcing draw
    ref = list(
        backbone.stream(
            slot,
            z[:, : p + 2],
            raw[:, : p + 2],
            p,
            False,
            False,
            **SF_STREAM,
            **{k: (v.slice_time(0, p + 2) if k == "actions" else v) for k, v in kwargs.items()},
        )
    )
    torch.testing.assert_close(z_sf[:, p : p + 2], torch.cat([f[0] for f in ref], dim=1))


def test_self_forced_loss_scores_only_the_video_after_the_rollout():
    backbone, z, raw, slot = relative_inputs(b=3, t=8)
    split = ContextSplit(
        prompt=torch.tensor([2, 2, 2]),
        steps=2,
        forced=torch.tensor([True, False, True]),
        cache_noise=(0.0, 0.3),
    )
    losses, per_frame = backbone.flow_matching_loss(z, raw, slot, self_forced=split)
    ctx = split.context_mask(8)
    assert not per_frame.scored_video[ctx].any()
    assert per_frame.scored_video[0, 4:].all() and per_frame.scored_video[2, 4:].all()
    # Forced samples' states are never scored; the unforced one keeps its usual loss.
    assert not per_frame.scored_state[[0, 2]].any()
    # Context frames sit at the cache level the rollout wrote them at.
    assert torch.allclose(per_frame.tau_video[ctx], torch.ones(()))
    assert torch.allclose(per_frame.tau_state[ctx], torch.full((), 0.7))
    assert losses["loss_total"].isfinite() and "loss_video_self_forced" in losses


def test_unforced_split_is_the_base_loss():
    backbone, z, raw, slot = relative_inputs(b=2, t=8)
    torch.manual_seed(5)
    base, _ = backbone.flow_matching_loss(z, raw, slot)
    split = ContextSplit(
        prompt=torch.tensor([2, 2]),
        steps=2,
        forced=torch.tensor([False, False]),
        cache_noise=(0.0, 0.3),
    )
    torch.manual_seed(5)
    same, _ = backbone.flow_matching_loss(z, raw, slot, self_forced=split)
    torch.testing.assert_close(same["loss_total"], base["loss_total"])


def test_self_forced_loss_reaches_every_parameter():
    backbone, z, raw, slot = relative_inputs(b=2, t=8)
    randomize_output_layers(backbone, seed=1)
    split = ContextSplit(
        prompt=torch.tensor([2, 2]),
        steps=2,
        forced=torch.tensor([True, False]),
        cache_noise=(0.0, 0.3),
    )
    losses, _ = backbone.flow_matching_loss(z, raw, slot, self_forced=split)
    losses["loss_total"].backward()
    missing = [n for n, p in backbone.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing


def test_rollout_under_autocast_leaves_every_weight_trainable():
    """The rollout runs inside the training step's autocast. Its no-grad weight casts must not
    be cached and reused by the loss (rollout_mode), or the weights get no gradient."""
    from training.self_forcing import rollout_mode

    backbone, z, raw, slot = relative_inputs(b=2, t=8)
    randomize_output_layers(backbone, seed=2)
    backbone.train()
    cfg = SelfForcingConfig(steps=2, prob=1.0, min_prompt=2, min_targets=2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with rollout_mode(backbone):
            z_sf, s_sf, split = backbone.self_forced_history(z, raw, slot, cfg, SF_STREAM)
        assert backbone.training
        losses, _ = backbone.flow_matching_loss(z_sf, s_sf, slot, self_forced=split)
    losses["loss_total"].backward()
    missing = [n for n, p in backbone.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing


# --- Self Forcing with distribution matching (dual_stream.self_forcing_dmd) ---

from dual_stream.self_forcing_dmd import dmd_generator_loss as dsw_dmd  # noqa: E402
from dual_stream.self_forcing_dmd import fake_score_loss as dsw_fake  # noqa: E402
from dual_stream.self_forcing_dmd import generator_rollout as dsw_rollout  # noqa: E402

DMD_SAMPLER = {
    "n_steps": 3,
    "schedule_type": "linear",
    "noise_level": 0.0,
    "state_noise_level": 0.3,
}


@pytest.mark.parametrize("variant", ["absolute", "relative", "actions"])
def test_dmd_rollout_is_differentiable_and_zero_when_fake_is_teacher(variant):
    backbone, z, raw, slot, kwargs = ROLLOUT_VARIANTS[variant]()
    randomize_output_layers(backbone, seed=4)
    import copy

    teacher, fake = copy.deepcopy(backbone), copy.deepcopy(backbone)
    a = backbone.encode_actions(kwargs["actions"], z.shape[1]) if "actions" in kwargs else None
    p, k = 2, 2
    z_gen, s_gen, raw_gen = dsw_rollout(
        backbone,
        z[:, :p],
        raw[:, :p],
        slot,
        k,
        DMD_SAMPLER,
        action_cond=None if a is None else a[:, : p + k],
    )
    assert z_gen.requires_grad and s_gen.requires_grad and raw_gen.shape == raw[:, p : p + k].shape
    (z_gen.float().pow(2).mean() + s_gen.float().pow(2).mean()).backward()
    assert backbone.head.weight.grad is not None and backbone.head.weight.grad.abs().sum() > 0
    zg = z_gen.detach().requires_grad_(True)
    sg = s_gen.detach().requires_grad_(True)
    ac = None if a is None else a[:, : p + k].detach()
    loss, _ = dsw_dmd(teacher, fake, z[:, :p], raw[:, :p], zg, sg, raw_gen, slot, None, ac, ac)
    loss.backward()
    assert zg.grad.abs().max() < 1e-5 and sg.grad.abs().max() < 1e-5
    lf = dsw_fake(
        fake, z[:, :p], raw[:, :p], z_gen.detach(), s_gen.detach(), raw_gen, slot, None, ac
    )
    lf.backward()
    assert lf.isfinite()
