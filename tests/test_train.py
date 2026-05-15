import os
import pytest
import torch

from src.train import train

BASE_CONFIG = {
    "experiment": {"name": "test_run", "seed": 42},
    "data": {
        "root": "./data",
        "val_split": 0.1,
        "batch_size": 256,
        "num_workers": 0,
        "normalize": {"mean": 0.1307, "std": 0.3081},
    },
    "model": {"hidden_dims": [64], "activation": "relu", "dropout": 0.0},
    "train": {
        "epochs": 1,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "checkpoint_dir": "./runs",
        "log_interval": 999,
    },
}


@pytest.fixture(scope="module")
def train_result():
    return train(BASE_CONFIG)


def test_returns_expected_keys(train_result):
    assert "best_val_loss" in train_result
    assert "best_val_acc" in train_result


def test_val_loss_is_positive(train_result):
    assert train_result["best_val_loss"] > 0.0


def test_val_acc_in_range(train_result):
    assert 0.0 <= train_result["best_val_acc"] <= 1.0


def test_checkpoint_created(train_result):
    ckpt = os.path.join("./runs", BASE_CONFIG["experiment"]["name"], "best.pt")
    assert os.path.isfile(ckpt)


def test_checkpoint_keys(train_result):
    ckpt = torch.load(
        os.path.join("./runs", BASE_CONFIG["experiment"]["name"], "best.pt"),
        map_location="cpu",
        weights_only=False,
    )
    for key in ("epoch", "model_state_dict", "optimizer_state_dict",
                "val_loss", "val_acc", "config", "normalize"):
        assert key in ckpt


def test_checkpoint_normalize_values(train_result):
    ckpt = torch.load(
        os.path.join("./runs", BASE_CONFIG["experiment"]["name"], "best.pt"),
        map_location="cpu",
        weights_only=False,
    )
    assert ckpt["normalize"]["mean"] == BASE_CONFIG["data"]["normalize"]["mean"]
    assert ckpt["normalize"]["std"]  == BASE_CONFIG["data"]["normalize"]["std"]


def test_sgd_optimizer():
    cfg = {**BASE_CONFIG, "train": {**BASE_CONFIG["train"], "optimizer": "sgd"}}
    result = train(cfg)
    assert "best_val_loss" in result
