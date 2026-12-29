"""Checkpoint resume layout checks beyond the main host tests."""

import pytest
import torch
from lm_blaze import Blaze
from torch import nn

torch.set_num_threads(1)


def test_resume_allows_extra_frozen_modules(tmp_path):
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(6, 4), nn.Tanh(), nn.Linear(4, 3))
    x = torch.randn(3, 6)
    ckpt = tmp_path / "state"
    with Blaze(model, sites={"0": (6, 4)}, task="test") as b:
        with b.probe("target"):
            model(x).sum().backward()
        b.select()
        for _ in range(2):
            model(x).sum().backward()
            b.step()
        expected = model(x).detach()
        b.save(ckpt)
    # Reload without repeating the training site subset. The unadapted second
    # projection remains frozen.
    with Blaze(model, checkpoint=ckpt) as b:
        assert b.names == ["0"]
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="layout"):
        Blaze(nn.Sequential(nn.Linear(6, 5)), checkpoint=ckpt)


def test_resume_restores_sliced_layout_without_explicit_sites(tmp_path):
    torch.manual_seed(8)
    model = nn.Sequential(nn.Linear(4, 8))
    x = torch.randn(3, 4)
    ckpt = tmp_path / "state"
    with Blaze(
        model,
        task="test",
        splits={"0": [3, 5]},
        max_sites=2,
        initial_rank=2,
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
    ) as b:
        with b.probe("target"):
            model(x)[..., :3].sum().backward()
        b.select()
        assert b.names == ["0[0..3]", "0[3..8]"]
        model(x)[..., :3].sum().backward()
        b.step()
        expected = model(x).detach()
        b.save(ckpt)
    with Blaze(model, checkpoint=ckpt) as b:
        assert b.names == ["0[0..3]", "0[3..8]"]
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
