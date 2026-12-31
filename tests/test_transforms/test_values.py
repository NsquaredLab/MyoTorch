"""The transforms calculate what they say, compared with NumPy."""

import numpy as np
import pytest
import torch
from scipy.signal import convolve2d

from myotorch import emg_tensor, named_tensor
from myotorch.transforms import (
    IB2,
    LSD,
    MAV,
    NDD,
    RMS,
    TSD,
    VAR,
    Bandpass,
    BatchNorm,
    Concat,
    Diff,
    Highpass,
    Index,
    InstanceNorm,
    Lowpass,
    Mean,
    MinMax,
    Normalize,
    Notch,
    Pad,
    SlopeSignChanges,
    Stack,
    Standardize,
    Transpose,
    WaveformLength,
    ZeroCrossings,
    ZScore,
)

FS = 2048


@pytest.fixture
def x():
    torch.manual_seed(0)
    return named_tensor(torch.randn(8, 100, dtype=torch.float64))


def _numpy(x):
    return x.rename(None).numpy()


@pytest.mark.parametrize(
    "transform, reference",
    [
        (RMS, lambda w: np.sqrt((w**2).mean())),
        (MAV, lambda w: np.abs(w).mean()),
        (VAR, lambda w: w.var(ddof=1)),
        (WaveformLength, lambda w: np.abs(np.diff(w)).sum()),
        (ZeroCrossings, lambda w: (np.diff(np.sign(w)) != 0).sum()),
        (SlopeSignChanges, lambda w: (np.diff(np.sign(np.diff(w))) != 0).sum()),
    ],
)
@pytest.mark.parametrize("window, stride", [(10, None), (20, 5), (100, 1)])
def test_window_features(x, transform, reference, window, stride):
    data = _numpy(x)
    starts = range(0, 100 - window + 1, stride or window)
    expected = [[reference(ch[s : s + window]) for s in starts] for ch in data]

    np.testing.assert_allclose(_numpy(transform(window, stride)(x)), expected)


def test_window_features_work_when_time_is_not_the_last_dimension(x):
    swapped = RMS(10)(Transpose(("time", "channel"))(x))
    assert swapped.names == ("time", "channel")
    np.testing.assert_allclose(_numpy(swapped).T, _numpy(RMS(10)(x)))


def _gain(transform, freq):
    """Amplitude of a sine after the filter, without its first half second."""
    t = torch.arange(2 * FS) / FS
    y = transform(named_tensor(0.5 * torch.sin(2 * torch.pi * freq * t)[None]))
    return (_numpy(y)[0, FS // 2 :].std() / (0.5 / np.sqrt(2))).item()


@pytest.mark.parametrize(
    "transform, passes, stops",
    [
        (Lowpass(100, fs=FS), [5, 20], [400, 800]),
        (Highpass(100, fs=FS), [400, 800], [5, 20]),
        (Bandpass(20, 450, fs=FS), [100, 150], [2, 950]),
        (Notch(50, fs=FS), [40, 60], [50]),
    ],
)
def test_filters_keep_their_band_and_remove_the_rest(transform, passes, stops):
    for freq in passes:
        assert _gain(transform, freq) == pytest.approx(1, abs=0.1), freq
    for freq in stops:
        assert _gain(transform, freq) < 0.05, freq


@pytest.mark.parametrize(
    "transform, reference",
    [
        (
            ZScore(),
            lambda d: (d - d.mean(1, keepdims=True)) / d.std(1, ddof=1, keepdims=True),
        ),
        (
            MinMax(range=(-1, 1)),
            lambda d: (
                2 * (d - d.min(1, keepdims=True)) / np.ptp(d, axis=1, keepdims=True) - 1
            ),
        ),
        (Normalize(), lambda d: d / np.linalg.norm(d, axis=0)),
        (
            InstanceNorm(eps=0),
            lambda d: (d - d.mean(1, keepdims=True)) / d.std(1, keepdims=True),
        ),
        (Standardize(1.0, 2.0), lambda d: (d - 1) / 2),
        (Diff(2), lambda d: np.diff(d, n=2)),
    ],
)
def test_normalizations(x, transform, reference):
    np.testing.assert_allclose(_numpy(transform(x)), reference(_numpy(x)), atol=1e-6)


def test_batch_norm_uses_the_batch():
    x = torch.randn(16, 4, 50, names=("batch", "channel", "time"))
    y = _numpy(BatchNorm()(x))
    np.testing.assert_allclose(y.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(y.std(0), 1, atol=1e-3)


def test_index(x):
    data = _numpy(x)
    np.testing.assert_array_equal(_numpy(Index([1, 5], dim="channel")(x)), data[[1, 5]])
    one = Index(3, dim="channel")(x)
    assert one.names == ("time",)
    np.testing.assert_array_equal(_numpy(one), data[3])


def test_stack_and_concat_keep_the_order(x):
    paths = {"rms": RMS(10), "mav": MAV(10)}
    rms, mav = _numpy(RMS(10)(x)), _numpy(MAV(10)(x))
    np.testing.assert_array_equal(_numpy(Stack(paths)(x)), np.stack([rms, mav]))
    np.testing.assert_array_equal(_numpy(Concat(paths)(x)), np.concatenate([rms, mav]))


@pytest.mark.parametrize(
    "mode, numpy_mode",
    [
        ("constant", "constant"),
        ("reflect", "reflect"),
        ("replicate", "edge"),
        ("circular", "wrap"),
    ],
)
@pytest.mark.parametrize("dim, axis", [("channel", 0), ("time", 1)])
def test_pad(x, mode, numpy_mode, dim, axis):
    padding = [(0, 0), (0, 0)]
    padding[axis] = (2, 3)
    np.testing.assert_array_equal(
        _numpy(Pad((2, 3), dim=dim, mode=mode)(x)),
        np.pad(_numpy(x), padding, mode=numpy_mode),
    )


def test_mean_can_keep_the_dimension(x):
    y = Mean(keepdim=True)(x)
    assert y.names == ("channel", "time")
    np.testing.assert_allclose(_numpy(y), _numpy(x).mean(1, keepdims=True))


@pytest.mark.parametrize(
    "transform, kernel",
    [
        (NDD, [[0, -0.25, 0], [-0.25, 1, -0.25], [0, -0.25, 0]]),
        (LSD, [[0, -1, 0], [0, 1, 0], [0, 0, 0]]),
        (TSD, [[0, 0, 0], [-1, 1, 0], [0, 0, 0]]),
        (IB2, [[0.25, -0.5, 0.25], [-0.5, 1, -0.5], [0.25, -0.5, 0.25]]),
    ],
)
def test_spatial_filter_uses_the_grid_and_leaves_the_others_alone(transform, kernel):
    grid = np.arange(15).reshape(3, 5)
    torch.manual_seed(0)
    x = emg_tensor(torch.randn(30, 7), grid_layouts=[grid, grid + 15])

    y = _numpy(transform(grids=[1])(x))

    data = _numpy(x)
    np.testing.assert_array_equal(y[:15], data[:15])
    for t in range(7):
        # conv2d does not flip the kernel, convolve2d does
        expected = convolve2d(data[15:, t].reshape(3, 5), np.flip(kernel), mode="same")
        np.testing.assert_allclose(y[15:, t].reshape(3, 5), expected, atol=1e-5)


def test_spatial_filter_counts_a_gap_in_the_grid_as_zero():
    grid = np.array([[-1, 0, 1], [2, 3, 4]])
    x = emg_tensor(torch.ones(5, 4), grid_layouts=[grid])
    y = _numpy(NDD()(x))
    # electrode 0 has the gap on its left and nothing above: 1 - (right + below) / 4
    np.testing.assert_allclose(y[0], 0.5)


def test_spatial_filter_needs_a_grid():
    with pytest.raises(Exception, match="grid_layouts"):
        NDD()(torch.randn(8, 100, names=("channel", "time")))
