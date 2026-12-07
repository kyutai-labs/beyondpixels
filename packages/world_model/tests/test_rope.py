"""The rotary position embeddings of ``world_model.layers.rope``: frequency bands, axis
layout and the relative-position property, through ``ml_utils.attention.apply_rotary_emb``."""

import math

import torch

from ml_utils.attention import apply_rotary_emb
from world_model.layers.rope import RoPE, SpatialRoPE2D


def _apply(vec: torch.Tensor, cos_sin, seq_len: int) -> torch.Tensor:
    """Apply a rotary embedding to a single (head_dim,) vector placed at every position.

    Returns the rotated vectors as ``(seq_len, head_dim)`` so ``out[p] = R(pos_p) @ vec``.
    """
    dim = vec.shape[0]
    x = vec.view(1, 1, 1, dim).expand(1, seq_len, 1, dim).contiguous()
    return apply_rotary_emb(x, cos_sin)[0, :, 0, :]


def _phase_per_freq(row: tuple, n_freqs: int, half_offset: int) -> torch.Tensor:
    """Recover the per-frequency rotation angle for one axis-half of a single position.

    ``cos``/``sin`` are ``repeat_interleave``-d, so channels ``(2m, 2m+1)`` share frequency
    ``m``; we read the angle back with ``atan2``.
    """
    cos_row, sin_row = row
    idx = half_offset + 2 * torch.arange(n_freqs)
    return torch.atan2(sin_row[idx], cos_row[idx])


# --------------------------------------------------------------------------------------
# SpatialRoPE2D
# --------------------------------------------------------------------------------------


def test_ropes_add_nothing_to_checkpoints():
    # Their frequencies are non-persistent buffers: no parameters, no state-dict keys.
    for rope in (SpatialRoPE2D(dim=32), RoPE(dim=32)):
        assert list(rope.parameters()) == [] and dict(rope.state_dict()) == {}


def test_spatial_axial_independence():
    # The first half of head_dim encodes the row, the second half the column; each half must
    # depend on its own axis only.
    dim, h, w = 32, 4, 5
    cos, sin = SpatialRoPE2D(dim=dim)(h, w, torch.device("cpu"))
    cos = cos.reshape(h, w, dim)
    sin = sin.reshape(h, w, dim)
    half = dim // 2

    # y-half (rows) is constant along a row, varies down a column.
    for r in range(h):
        for c in range(w):
            assert torch.allclose(cos[r, c, :half], cos[r, 0, :half])
            assert torch.allclose(sin[r, c, :half], sin[r, 0, :half])
    assert not torch.allclose(cos[1, 0, :half], cos[0, 0, :half])

    # x-half (cols) is constant down a column, varies along a row.
    for r in range(h):
        for c in range(w):
            assert torch.allclose(cos[r, c, half:], cos[0, c, half:])
            assert torch.allclose(sin[r, c, half:], sin[0, c, half:])
    assert not torch.allclose(cos[0, 1, half:], cos[0, 0, half:])


def test_spatial_band_endpoints():
    # Read the per-frequency angles of the y-half one token away from the origin (row=1).
    # Positions are raw token indices, so the coordinate is exactly 1 and each angle equals
    # inv_freq[m] directly. (atan2 wraps to [-pi, pi], hence .abs() at the top.)
    dim, h, w, max_period = 32, 9, 16, 32.0
    rope = SpatialRoPE2D(dim=dim, max_period=max_period)
    cos, sin = rope(h, w, torch.device("cpu"))
    row1 = (cos[w], sin[w])  # index (row=1, col=0) -> 1*w + 0
    inv_freq = _phase_per_freq(row1, rope.n_freqs, half_offset=0).abs()

    # Fine end is the two-token Nyquist wavelength -> half-turn (pi) per adjacent token.
    assert torch.isclose(inv_freq[-1], torch.tensor(math.pi), atol=1e-4)
    # Coarse end is set by max_period: lowest angular frequency is 2*pi/max_period (rad/token).
    assert torch.isclose(inv_freq[0], torch.tensor(2 * math.pi / max_period), atol=1e-4)
    # Frequencies are monotonically increasing (log-spaced low -> high).
    assert torch.all(torch.diff(inv_freq) > 0)
    # Endpoints are independent of grid size (token units): a different grid gives the same band.
    cos2, sin2 = SpatialRoPE2D(dim=dim, max_period=max_period)(5, 40, torch.device("cpu"))
    inv_freq2 = _phase_per_freq((cos2[40], sin2[40]), rope.n_freqs, half_offset=0).abs()
    assert torch.allclose(inv_freq, inv_freq2, atol=1e-5)


def test_spatial_relative_position_invariance():
    # The defining RoPE property: <R(p_i) q, R(p_j) k> depends only on the relative offset
    # p_i - p_j. For the axial 2D rope that means the attention logit depends only on
    # (delta_row, delta_col). Use one fixed q and one fixed k at every position.
    torch.manual_seed(0)
    dim, h, w = 8, 4, 5
    seq = h * w
    cos_sin = SpatialRoPE2D(dim=dim, max_period=8.0)(h, w, torch.device("cpu"))
    q = _apply(torch.randn(dim), cos_sin, seq)
    k = _apply(torch.randn(dim), cos_sin, seq)
    scores = q @ k.T  # (seq, seq); scores[i, j] = <R(p_i) q0, R(p_j) k0>

    by_offset: dict[tuple, float] = {}
    for i in range(seq):
        for j in range(seq):
            offset = (i // w - j // w, i % w - j % w)
            if offset in by_offset:
                assert math.isclose(scores[i, j].item(), by_offset[offset], abs_tol=1e-4)
            else:
                by_offset[offset] = scores[i, j].item()


# --------------------------------------------------------------------------------------
# RoPE (temporal, 1D) -- guards the shared rotary machinery / convention
# --------------------------------------------------------------------------------------


def test_temporal_shape_and_origin():
    dim = 16
    cos, sin = RoPE(dim=dim)(6, torch.device("cpu"))
    assert cos.shape == (6, dim) and sin.shape == (6, dim)
    assert torch.allclose(cos[0], torch.ones(dim))  # frame 0 -> zero rotation
    assert torch.allclose(sin[0], torch.zeros(dim))


def test_temporal_relative_position_invariance():
    # Same RoPE property along the time axis: attention logits are Toeplitz (depend only on
    # the frame offset i - j).
    torch.manual_seed(0)
    dim, n = 8, 7
    cos_sin = RoPE(dim=dim)(n, torch.device("cpu"))
    q = _apply(torch.randn(dim), cos_sin, n)
    k = _apply(torch.randn(dim), cos_sin, n)
    scores = q @ k.T
    for i in range(n):
        for j in range(n):
            if i + 1 < n and j + 1 < n:
                assert math.isclose(scores[i, j].item(), scores[i + 1, j + 1].item(), abs_tol=1e-4)
