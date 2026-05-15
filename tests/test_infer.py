import math
import os
import pytest
import torch
from torchvision.transforms import Normalize

from src.infer import load_model_and_transform, predict
from src.model import MNISTNet

CKPT_PATH = os.path.join("./runs", "test_run", "best.pt")

INFER_CONFIG = {
    "infer": {"checkpoint": CKPT_PATH},
}


@pytest.fixture(scope="module")
def model_and_transform():
    if not os.path.isfile(CKPT_PATH):
        pytest.skip("checkpoint not found — run test_train first")
    return load_model_and_transform(INFER_CONFIG)


@pytest.fixture(scope="module")
def model(model_and_transform):
    return model_and_transform[0]


@pytest.fixture(scope="module")
def transform(model_and_transform):
    return model_and_transform[1]


def test_load_model_returns_mnist_net(model):
    assert isinstance(model, MNISTNet)


def test_model_in_eval_mode(model):
    assert not model.training


def test_transform_contains_normalize(transform):
    """Transform must include Normalize — verifies it came from the checkpoint, not a bare ToTensor."""
    assert any(isinstance(s, Normalize) for s in transform.transforms)


def test_transform_stats_match_checkpoint(transform):
    """Normalize stats must match what was stored in the checkpoint."""
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    norm_step = next(s for s in transform.transforms if isinstance(s, Normalize))
    assert norm_step.mean == [ckpt["normalize"]["mean"]]
    assert norm_step.std  == [ckpt["normalize"]["std"]]


def test_predict_label_in_range(model):
    x = torch.randn(1, 28, 28)
    label, _ = predict(model, x)
    assert 0 <= label <= 9


def test_predict_probs_sum_to_one(model):
    x = torch.randn(1, 28, 28)
    _, probs = predict(model, x)
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-5)


def test_predict_probs_length(model):
    x = torch.randn(1, 784)
    _, probs = predict(model, x)
    assert len(probs) == 10


def test_predict_all_probs_non_negative(model):
    x = torch.randn(1, 28, 28)
    _, probs = predict(model, x)
    assert all(p >= 0.0 for p in probs)


def test_predict_deterministic_in_eval(model):
    x = torch.randn(1, 28, 28)
    label_a, probs_a = predict(model, x)
    label_b, probs_b = predict(model, x)
    assert label_a == label_b
    assert probs_a == probs_b
