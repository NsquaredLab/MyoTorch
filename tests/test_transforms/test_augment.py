"""The augmentations change the signal the way their parameters say."""

import numpy as np
import pytest
import torch

from myotorch import named_tensor
from myotorch.transforms import (
    ChannelShuffle,
    Cutout,
    Dropout,
    GaussianNoise,
    MagnitudeWarp,
    Scale,
    TimeShift,
    TimeWarp,
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def _ramp():
    """Four channels, each sample is unique and never zero."""
    return named_tensor(torch.arange(1, 401, dtype=torch.float32).reshape(4, 100))


@pytest.mark.parametrize(
    "transform",
    [GaussianNoise, MagnitudeWarp, TimeWarp, ChannelShuffle, TimeShift, Scale, Cutout],
)
def test_probability_zero_changes_nothing(transform):
    x = _ramp()
    assert torch.equal(transform(p=0.0)(x).rename(None), x.rename(None))


def test_same_seed_gives_the_same_result():
    x = _ramp()
    results = []
    for _ in range(2):
        torch.manual_seed(3)
        results.append(GaussianNoise()(x).rename(None))
    assert torch.equal(*results)


def test_noise_has_the_given_strength():
    noise = GaussianNoise(std=0.3)(named_tensor(torch.zeros(50, 2000))).rename(None)
    assert noise.mean().item() == pytest.approx(0, abs=0.01)
    assert noise.std().item() == pytest.approx(0.3, rel=0.02)


def test_magnitude_warp_scales_all_channels_with_one_smooth_curve():
    curve = MagnitudeWarp(sigma=0.2, n_knots=4)(
        named_tensor(torch.ones(3, 100))
    ).rename(None)
    assert torch.equal(curve[0], curve[1])
    assert curve.std() > 0
    assert curve.diff(dim=1).abs().max() < 0.05


def test_time_warp_without_strength_changes_nothing():
    x = _ramp()
    np.testing.assert_allclose(
        TimeWarp(sigma=0.0)(x).rename(None), x.rename(None), rtol=1e-4
    )


def test_time_warp_stays_inside_the_signal():
    x, y = _ramp(), TimeWarp(sigma=0.3)(_ramp())
    assert not torch.equal(x.rename(None), y.rename(None))
    for before, after in zip(x.rename(None), y.rename(None)):
        assert before.min() - 1e-2 <= after.min() and after.max() <= before.max() + 1e-2


def test_channel_dropout_removes_whole_channels():
    y = Dropout(p=0.5, dim="channel")(named_tensor(torch.ones(1000, 10))).rename(None)
    kept = y.sum(1)
    assert set(kept.tolist()) == {0.0, 10.0}
    assert (kept == 0).float().mean().item() == pytest.approx(0.5, abs=0.06)


def test_dropout_is_off_in_evaluation():
    x = _ramp()
    assert Dropout(p=0.9).eval()(x) is x


def test_channel_shuffle_keeps_every_channel():
    x = named_tensor(torch.arange(32.0).repeat(5, 1).T.contiguous())
    y = ChannelShuffle(p=1.0)(x).rename(None)
    assert not torch.equal(y, x.rename(None))
    assert torch.equal(y.sort(dim=0).values, x.rename(None))


@pytest.mark.parametrize("fill", ["zero", "wrap", "edge"])
@pytest.mark.parametrize("shift", [7, -7])
def test_time_shift_fills_the_free_samples(monkeypatch, fill, shift):
    monkeypatch.setattr(torch, "randint", lambda *_: torch.tensor([shift]))
    x = _ramp()
    data = x.rename(None).numpy()

    y = TimeShift(20, p=1.0, fill=fill)(x).rename(None).numpy()

    padding = (7, 0) if shift > 0 else (0, 7)
    kept = data[:, :-7] if shift > 0 else data[:, 7:]
    if fill == "wrap":
        expected = np.roll(data, shift, axis=1)
    else:
        mode = {"zero": "constant", "edge": "edge"}[fill]
        expected = np.pad(kept, ((0, 0), padding), mode=mode)
    np.testing.assert_array_equal(y, expected)


def test_scale_uses_one_factor_in_the_range():
    x = _ramp()
    factor = Scale((0.8, 1.2))(x).rename(None) / x.rename(None)
    assert 0.8 <= factor.min() and factor.max() <= 1.2
    assert factor.std() < 1e-6


@pytest.mark.parametrize("length", [30, 0.3])
def test_cutout_removes_one_block(length):
    y = Cutout(n_holes=1, length=length, p=1.0)(_ramp()).rename(None)
    zeros = (y == 0).all(dim=0).nonzero().flatten()
    assert (y == 0).sum() == 4 * 30
    assert zeros.tolist() == list(range(zeros[0], zeros[0] + 30))
