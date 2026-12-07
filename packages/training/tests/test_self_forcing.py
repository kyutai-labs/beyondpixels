import pytest
import torch

from training.self_forcing import ContextSplit, SelfForcingConfig, sample_split, splice


def test_off_by_default_and_legacy_unroll_keys_mean_through():
    assert not SelfForcingConfig.from_run({}).enabled
    assert not SelfForcingConfig.from_run({"self_forcing": {"mode": "context", "steps": 0}}).enabled
    legacy = SelfForcingConfig.from_run({"unroll_steps": 8, "unroll_grad": "last_step"})
    assert (
        legacy.enabled
        and legacy.mode == "through"
        and legacy.steps == 8
        and legacy.grad == "last_step"
    )
    block = SelfForcingConfig.from_run(
        {"self_forcing": {"mode": "context", "steps": 4, "prob": 1.0}}
    )
    assert block.mode == "context" and block.steps == 4 and block.prob == 1.0


def test_split_leaves_prompt_and_targets():
    cfg = SelfForcingConfig(steps=3, prob=1.0, min_prompt=2, min_targets=4)
    for seed in range(50):
        g = torch.Generator().manual_seed(seed)
        split = sample_split(cfg, 5, 12, torch.device("cpu"), generator=g)
        p = int(split.prompt[0])
        assert (split.prompt == p).all()  # one prompt length per batch: the rollout is batched
        assert 2 <= p and p + 3 + 4 <= 12
        ctx, roll = split.context_mask(12), split.rollout_mask(12)
        assert ctx[:, : p + 3].all() and not ctx[:, p + 3 :].any()
        assert roll[:, p : p + 3].all() and roll.sum() == 5 * 3


def test_split_respects_eligibility_and_prob():
    cfg = SelfForcingConfig(steps=2, prob=1.0)
    eligible = torch.tensor([True, False, True])
    split = sample_split(cfg, 3, 16, torch.device("cpu"), eligible=eligible)
    assert split.forced.tolist() == [True, False, True]
    assert not split.context_mask(16)[1].any()
    none = sample_split(SelfForcingConfig(steps=2, prob=0.0), 3, 16, torch.device("cpu"))
    assert not none.forced.any() and not none.context_mask(16).any()


def test_split_that_cannot_fit_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        sample_split(
            SelfForcingConfig(steps=8, min_prompt=4, min_targets=4), 2, 12, torch.device("cpu")
        )


def test_splice_replaces_only_the_rollout_frames_of_forced_samples():
    real, rolled = torch.zeros(2, 6, 3, 2), torch.ones(2, 6, 3, 2)
    split = ContextSplit(prompt=torch.tensor([2, 2]), steps=2, forced=torch.tensor([True, False]))
    out = splice(real, rolled, split)
    assert out[0, 2:4].eq(1).all() and out[0, :2].eq(0).all() and out[0, 4:].eq(0).all()
    assert out[1].eq(0).all()


def test_every_batch_forces_the_same_number_of_samples():
    # Equal rollout work on every DDP rank: round(prob * b) forced, whatever the draw.
    cfg = SelfForcingConfig(steps=2, prob=0.5, min_prompt=2, min_targets=2)
    counts = {
        int(
            sample_split(
                cfg, 3, 12, torch.device("cpu"), generator=torch.Generator().manual_seed(s)
            ).forced.sum()
        )
        for s in range(40)
    }
    assert counts == {2}
    counts = {
        int(
            sample_split(
                cfg, 4, 12, torch.device("cpu"), generator=torch.Generator().manual_seed(s)
            ).forced.sum()
        )
        for s in range(40)
    }
    assert counts == {2}
