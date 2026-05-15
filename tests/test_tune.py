import itertools
import os
import pytest

from src.tune import tune, _grid_combos, _random_combos, _build_trial_config

BASE_CONFIG = {
    "experiment": {"name": "tune_test", "seed": 0},
    "data": {"root": "./data", "val_split": 0.1, "batch_size": 256, "num_workers": 0,
             "normalize": {"mean": 0.1307, "std": 0.3081}},
    "model": {"hidden_dims": [64], "activation": "relu", "dropout": 0.0},
    "train": {
        "epochs": 1,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "checkpoint_dir": "./runs",
        "log_interval": 9999,
    },
    "tune": {
        "strategy": "grid",
        "n_trials": 2,
        "search_space": {
            "learning_rate": [1e-3, 1e-2],
            "batch_size": [256],
        },
    },
}


# --- unit tests for combo generators (no training) ---

def test_grid_combos_count():
    space = {"learning_rate": [1e-3, 1e-2], "batch_size": [32, 64]}
    combos = list(_grid_combos(space))
    assert len(combos) == 4


def test_grid_combos_cartesian():
    space = {"lr": [0.1, 0.01], "bs": [32, 64]}
    combos = list(_grid_combos(space))
    expected = [{"lr": lr, "bs": bs} for lr, bs in itertools.product([0.1, 0.01], [32, 64])]
    assert combos == expected


def test_random_combos_count():
    space = {"learning_rate": [1e-4, 1e-3, 1e-2], "dropout": [0.0, 0.3, 0.5]}
    combos = list(_random_combos(space, n_trials=5, seed=42))
    assert len(combos) == 5


def test_random_combos_unique():
    space = {"learning_rate": [1e-4, 1e-3, 1e-2], "dropout": [0.0, 0.3, 0.5]}
    combos = list(_random_combos(space, n_trials=5, seed=42))
    tuples = [tuple(c.values()) for c in combos]
    assert len(tuples) == len(set(tuples))


def test_random_combos_reproducible():
    space = {"learning_rate": [1e-4, 1e-3, 1e-2], "dropout": [0.0, 0.3]}
    a = list(_random_combos(space, n_trials=3, seed=7))
    b = list(_random_combos(space, n_trials=3, seed=7))
    assert a == b


def test_build_trial_config_overrides():
    import copy
    cfg = copy.deepcopy(BASE_CONFIG)
    combo = {"learning_rate": 0.01, "batch_size": 128}
    trial = _build_trial_config(cfg, combo, 1)
    assert trial["train"]["learning_rate"] == 0.01
    assert trial["data"]["batch_size"] == 128


def test_build_trial_config_name():
    import copy
    cfg = copy.deepcopy(BASE_CONFIG)
    trial = _build_trial_config(cfg, {}, 5)
    assert "005" in trial["experiment"]["name"]


def test_build_trial_config_does_not_mutate_base():
    import copy
    cfg = copy.deepcopy(BASE_CONFIG)
    original_lr = cfg["train"]["learning_rate"]
    _build_trial_config(cfg, {"learning_rate": 9.9}, 1)
    assert cfg["train"]["learning_rate"] == original_lr


# --- integration test (runs 2 actual training trials) ---

@pytest.fixture(scope="module")
def tune_result():
    return tune(BASE_CONFIG)


def test_tune_returns_required_keys(tune_result):
    for key in ("config", "val_loss", "val_acc"):
        assert key in tune_result


def test_tune_val_loss_positive(tune_result):
    assert tune_result["val_loss"] > 0.0


def test_tune_val_acc_in_range(tune_result):
    assert 0.0 <= tune_result["val_acc"] <= 1.0


def test_tune_best_checkpoint_created(tune_result):
    best_dir = os.path.join("./runs", "tune_test_best_trial")
    assert os.path.isdir(best_dir)
    assert os.path.isfile(os.path.join(best_dir, "best.pt"))


def test_tune_unknown_strategy_raises():
    import copy
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["tune"]["strategy"] = "bayesian"
    with pytest.raises(ValueError, match="Unknown tuning strategy"):
        tune(cfg)
