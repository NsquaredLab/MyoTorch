"""Every exported transform runs, with and without dimension names."""

import inspect

import pytest
import torch

from myotorch import emg_tensor, transforms
from myotorch.transforms import TransformError

GRID = torch.arange(8).reshape(2, 4).numpy()

# name -> (transform, output shape, output names) for an input of (batch 3, channel 8, time 100)
SAME = ((3, 8, 100), ("batch", "channel", "time"))
WINDOWS = ((3, 8, 10), ("batch", "channel", "time"))
CASES = {
    "RMS": (lambda t: t.RMS(10), *WINDOWS),
    "MAV": (lambda t: t.MAV(10), *WINDOWS),
    "VAR": (lambda t: t.VAR(10), *WINDOWS),
    "ZeroCrossings": (lambda t: t.ZeroCrossings(10), *WINDOWS),
    "SlopeSignChanges": (lambda t: t.SlopeSignChanges(10), *WINDOWS),
    "WaveformLength": (lambda t: t.WaveformLength(10), *WINDOWS),
    "Rectify": (lambda t: t.Rectify(), *SAME),
    "Bandpass": (lambda t: t.Bandpass(20, 450, fs=2048), *SAME),
    "Highpass": (lambda t: t.Highpass(20, fs=2048), *SAME),
    "Lowpass": (lambda t: t.Lowpass(450, fs=2048), *SAME),
    "Notch": (lambda t: t.Notch(50, fs=2048), *SAME),
    "Diff": (lambda t: t.Diff(), (3, 8, 99), SAME[1]),
    "ZScore": (lambda t: t.ZScore(), *SAME),
    "MinMax": (lambda t: t.MinMax(), *SAME),
    "Normalize": (lambda t: t.Normalize(), *SAME),
    "InstanceNorm": (lambda t: t.InstanceNorm(), *SAME),
    "LayerNorm": (lambda t: t.LayerNorm((8, 100)), *SAME),
    "BatchNorm": (lambda t: t.BatchNorm(), *SAME),
    "ClampRange": (lambda t: t.ClampRange(-1, 1), *SAME),
    "Standardize": (lambda t: t.Standardize(1.0, 2.0), *SAME),
    "Reshape": (
        lambda t: t.Reshape((3, 2, 4, 100), names=("batch", "row", "col", "time")),
        (3, 2, 4, 100),
        ("batch", "row", "col", "time"),
    ),
    "Index": (lambda t: t.Index(slice(0, 5), dim="channel"), (3, 5, 100), SAME[1]),
    "Flatten": (lambda t: t.Flatten(1, 2), (3, 800), (None, None)),
    "Squeeze": (lambda t: t.Squeeze(), (3, 8, 100), (None, None, None)),
    "Unsqueeze": (
        lambda t: t.Unsqueeze(1, name="representation"),
        (3, 1, 8, 100),
        ("batch", "representation", "channel", "time"),
    ),
    "Transpose": (
        lambda t: t.Transpose((0, 2, 1)),
        (3, 100, 8),
        ("batch", "time", "channel"),
    ),
    "Mean": (lambda t: t.Mean(), (3, 8), ("batch", "channel")),
    "Sum": (lambda t: t.Sum(), (3, 8), ("batch", "channel")),
    "Stack": (
        lambda t: t.Stack({"a": t.Identity(), "b": t.Rectify()}),
        (2, 3, 8, 100),
        ("representation", "batch", "channel", "time"),
    ),
    "Concat": (
        lambda t: t.Concat({"a": t.Identity(), "b": t.Rectify()}),
        (3, 16, 100),
        SAME[1],
    ),
    "Lambda": (lambda t: t.Lambda(lambda x: x * 2), *SAME),
    "Identity": (lambda t: t.Identity(), *SAME),
    "Repeat": (lambda t: t.Repeat(2), (3, 16, 100), SAME[1]),
    "Pad": (lambda t: t.Pad((2, 3)), (3, 8, 105), SAME[1]),
    "GaussianNoise": (lambda t: t.GaussianNoise(), *SAME),
    "MagnitudeWarp": (lambda t: t.MagnitudeWarp(), *SAME),
    "TimeWarp": (lambda t: t.TimeWarp(), *SAME),
    "Dropout": (lambda t: t.Dropout(), *SAME),
    "ChannelShuffle": (lambda t: t.ChannelShuffle(p=1.0), *SAME),
    "TimeShift": (lambda t: t.TimeShift(20, p=1.0), *SAME),
    "Scale": (lambda t: t.Scale(), *SAME),
    "Cutout": (lambda t: t.Cutout(p=1.0), *SAME),
    "SpatialFilter": (lambda t: t.SpatialFilter(), *SAME),
    "NDD": (lambda t: t.NDD(), *SAME),
    "LSD": (lambda t: t.LSD(), *SAME),
    "TSD": (lambda t: t.TSD(), *SAME),
    "IB2": (lambda t: t.IB2(), *SAME),
}


def _run(name, x):
    torch.manual_seed(1)
    return CASES[name][0](transforms)(x)


def test_no_exported_transform_is_missing_here():
    exported = {
        name
        for name in transforms.__all__
        if inspect.isclass(cls := getattr(transforms, name))
        and issubclass(cls, transforms.Transform)
        and not inspect.isabstract(cls)
    }
    assert exported - {"SlidingWindowTransform"} == set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_named_tensor_keeps_its_names_and_gives_the_right_shape(name):
    _, shape, names = CASES[name]
    torch.manual_seed(0)
    x = emg_tensor(torch.randn(3, 8, 100), grid_layouts=[GRID])
    before = x.rename(None).clone()

    y = _run(name, x)

    assert tuple(y.shape) == shape
    assert y.names == names
    assert torch.isfinite(y.rename(None)).all()
    assert torch.equal(x.rename(None), before), "the input was changed"


@pytest.mark.parametrize("name", CASES)
def test_unnamed_tensor_gives_the_same_values(name):
    torch.manual_seed(0)
    data = torch.randn(3, 8, 100)
    named = emg_tensor(data, grid_layouts=[GRID])
    unnamed = data.clone()
    unnamed.grid_layouts = [GRID]

    assert torch.equal(_run(name, unnamed).rename(None), _run(name, named).rename(None))


def test_unknown_dimension_is_refused():
    with pytest.raises(ValueError, match="'row' not found"):
        transforms.ZScore(dim="row")(emg_tensor(torch.randn(8, 100)))


def test_error_names_the_transform_and_the_shape():
    with pytest.raises(TransformError, match=r"RMS[\s\S]*\[8, 100\]"):
        transforms.RMS(window_size=500)(emg_tensor(torch.randn(8, 100)))


def test_sampling_frequency_and_grids_survive_a_pipeline():
    x = emg_tensor(torch.randn(8, 100), fs=1000.0, grid_layouts=[GRID])
    y = transforms.Compose([transforms.ZScore(), transforms.NDD(), transforms.RMS(10)])(
        x
    )
    assert y.fs == 1000.0
    assert y.grid_layouts[0] is GRID
