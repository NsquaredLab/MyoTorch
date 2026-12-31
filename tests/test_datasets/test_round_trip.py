"""A dataset that is written comes back with the right samples."""

import numpy as np
import pytest
import torch

from myotorch.datasets import DataModule, DatasetCreator, Modality, SupervisedDataset
from myotorch.datasets.presets import (
    embc_eval_transform,
    embc_kinematics_transform,
    embc_target_transform,
    embc_train_transform,
)

LENGTH = 6000  # validation gets 4 % of it, more than one window
WINDOW = 192


@pytest.fixture(scope="module")
def recording():
    """Two tasks. Kinematics holds the sample number, so a window tells where it is from."""
    rng = np.random.default_rng(0)
    emg = {task: rng.normal(size=(4, LENGTH)).astype(np.float32) for task in ("1", "2")}
    number = np.arange(LENGTH, dtype=np.float32)
    kinematics = {
        task: np.broadcast_to(number + 10_000 * int(task), (21, 3, LENGTH)).copy()
        for task in emg
    }
    return emg, kinematics


@pytest.fixture(scope="module")
def dataset(recording, tmp_path_factory):
    emg, kinematics = recording
    path = tmp_path_factory.mktemp("dataset") / "data.zip"
    DatasetCreator(
        modalities={
            "emg": Modality(data=emg, dims=("channel", "time")),
            "kinematics": Modality(
                data=kinematics,
                dims=("dof", "time"),
                transform=embc_kinematics_transform(),
            ),
        },
        sampling_frequency=2048.0,
        save_path=path,
        test_ratio=0.2,
        val_ratio=0.2,
        debug_level=0,
    ).create()
    return path


def _open(path, split="training", **kwargs):
    kwargs = {"window_size": WINDOW, "window_stride": WINDOW, "device": "cpu"} | kwargs
    return SupervisedDataset(path, split=split, **kwargs)


@pytest.mark.parametrize("split", ["training", "validation", "testing"])
def test_emg_and_kinematics_come_from_the_same_samples(dataset, recording, split):
    emg, _ = recording
    windows = _open(dataset, split)
    assert len(windows) > 0
    for i in range(len(windows)):
        inputs, targets = windows[i]
        assert inputs["emg"].names == ("channel", "time")
        assert targets["kinematics"].names == ("dof", "time")
        assert targets["kinematics"].shape == (60, WINDOW)

        task, sample = divmod(
            targets["kinematics"].rename(None)[0].long().numpy(), 10_000
        )
        assert len(set(task)) == 1
        np.testing.assert_array_equal(
            inputs["emg"].rename(None).numpy(), emg[str(task[0])][:, sample]
        )


def test_the_splits_share_no_sample_and_lose_none(dataset):
    seen = []
    for split in ("training", "validation", "testing"):
        windows = _open(dataset, split, window_size=1, window_stride=1)
        seen += [
            windows[i][1]["kinematics"].rename(None)[0].item()
            for i in range(len(windows))
        ]
    assert len(seen) == len(set(seen)) == 2 * LENGTH


def test_random_windows_repeat_with_the_same_seed(dataset):
    first, second = (
        _open(dataset, window_stride=None, n_windows=5, seed=1) for _ in range(2)
    )
    for i in range(5):
        assert torch.equal(
            first[i][0]["emg"].rename(None), second[i][0]["emg"].rename(None)
        )


def test_without_a_device_the_windows_are_numpy(dataset):
    inputs, _ = _open(dataset, device=None)[0]
    assert isinstance(inputs["emg"], np.ndarray)


@pytest.mark.parametrize(
    "transform",
    [
        embc_train_transform(),
        embc_train_transform(augmentation="warp"),
        embc_train_transform(augmentation="none"),
        embc_eval_transform(),
    ],
)
def test_embc_preset(dataset, transform):
    windows = _open(
        dataset, transform=transform, target_transform=embc_target_transform()
    )
    inputs, targets = windows[0]
    assert inputs["emg"].names == ("representation", "channel", "time")
    assert inputs["emg"].shape == (2, 4, WINDOW)
    assert targets["kinematics"].names == ("dof",)
    assert targets["kinematics"].shape == (60,)


def test_data_module_gives_batches(dataset):
    module = DataModule(
        dataset,
        inputs=["emg"],
        targets=["kinematics"],
        window_size=WINDOW,
        n_windows_per_epoch=8,
        batch_size=4,
        num_workers=0,
        device="cpu",
        train_transform=embc_train_transform(),
        target_transform=embc_target_transform(),
    )
    module.setup("fit")
    inputs, targets = next(iter(module.train_dataloader()))
    # one input and one target come as tensors, without the dict
    assert inputs.shape == (4, 2, 4, WINDOW)
    assert targets.shape == (4, 60)


def test_a_missing_modality_is_refused(dataset):
    with pytest.raises(ValueError, match="eeg"):
        _open(dataset, inputs=["eeg"])


def test_a_window_longer_than_the_recording_is_refused(dataset):
    with pytest.raises(ValueError, match="long enough"):
        _open(dataset, window_size=5000)
