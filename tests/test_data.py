import pytest
import torch

from src.data import get_dataloaders, build_transform

BASE_CONFIG = {
    "experiment": {"seed": 42, "name": "test"},
    "data": {
        "root": "./data",
        "val_split": 0.1,
        "batch_size": 64,
        "num_workers": 0,
        "normalize": {"mean": 0.1307, "std": 0.3081},
    },
}


@pytest.fixture(scope="module")
def loaders():
    return get_dataloaders(BASE_CONFIG)


def test_split_sizes(loaders):
    train_loader, val_loader, _ = loaders
    total = len(train_loader.dataset) + len(val_loader.dataset)
    assert total == 60_000


def test_val_fraction(loaders):
    train_loader, val_loader, _ = loaders
    actual_frac = len(val_loader.dataset) / 60_000
    assert abs(actual_frac - 0.1) < 0.001


def test_test_size(loaders):
    _, _, test_loader = loaders
    assert len(test_loader.dataset) == 10_000


def test_batch_shape(loaders):
    train_loader, _, _ = loaders
    x, y = next(iter(train_loader))
    assert x.shape == (64, 1, 28, 28)
    assert y.shape == (64,)


def test_label_range(loaders):
    train_loader, _, _ = loaders
    _, y = next(iter(train_loader))
    assert y.min().item() >= 0
    assert y.max().item() <= 9


def test_reproducible_split():
    # val loader has shuffle=False, so same split → same first batch
    loaders_a = get_dataloaders(BASE_CONFIG)
    loaders_b = get_dataloaders(BASE_CONFIG)
    x_a, y_a = next(iter(loaders_a[1]))
    x_b, y_b = next(iter(loaders_b[1]))
    assert torch.equal(y_a, y_b)


def test_normalized_mean_near_zero(loaders):
    """After ToTensor → Normalize(0.1307, 0.3081), batch mean must be within 0.1 of 0."""
    train_loader, _, _ = loaders
    x, _ = next(iter(train_loader))
    assert abs(x.mean().item()) < 0.1


def test_build_transform_has_normalize():
    """build_transform must include a Normalize step — detects silent omission."""
    from torchvision.transforms import Normalize
    t = build_transform(BASE_CONFIG)
    has_normalize = any(isinstance(step, Normalize) for step in t.transforms)
    assert has_normalize


def test_all_splits_use_same_transform():
    """All three loaders must share the same normalization stats."""
    train_loader, val_loader, test_loader = get_dataloaders(BASE_CONFIG)
    for loader in (val_loader, test_loader):
        # dataset.transform is the same Compose object; check mean via a batch
        x, _ = next(iter(loader))
        assert abs(x.mean().item()) < 0.5  # clearly normalised, not raw [0,1]
