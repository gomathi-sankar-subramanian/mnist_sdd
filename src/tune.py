import argparse
import copy
import itertools
import random

from src.data import load_config
from src.train import train

# Maps search_space key → (config section, config key)
_KEY_MAP = {
    "learning_rate": ("train", "learning_rate"),
    "hidden_dims":   ("model", "hidden_dims"),
    "dropout":       ("model", "dropout"),
    "batch_size":    ("data",  "batch_size"),
}


def _build_trial_config(base_config: dict, combo: dict, trial_idx: int) -> dict:
    cfg = copy.deepcopy(base_config)
    for key, value in combo.items():
        section, field = _KEY_MAP[key]
        cfg[section][field] = value
    cfg["experiment"]["name"] = f"{base_config['experiment']['name']}_trial{trial_idx:03d}"
    return cfg


def _grid_combos(search_space: dict) -> list[dict]:
    keys = list(search_space.keys())
    for values in itertools.product(*[search_space[k] for k in keys]):
        yield dict(zip(keys, values))


def _random_combos(search_space: dict, n_trials: int, seed: int):
    rng = random.Random(seed)
    keys = list(search_space.keys())
    seen = set()
    attempts = 0
    max_attempts = n_trials * 10
    while len(seen) < n_trials and attempts < max_attempts:
        combo = tuple(rng.choice(search_space[k]) for k in keys)
        attempts += 1
        if combo not in seen:
            seen.add(combo)
            yield dict(zip(keys, combo))


def tune(config: dict) -> dict:
    """Run all trials. Return dict with keys: config, val_loss, val_acc."""
    cfg_tune = config["tune"]
    search_space = cfg_tune["search_space"]
    strategy = cfg_tune["strategy"]
    seed = config["experiment"]["seed"]

    if strategy == "grid":
        combos = list(_grid_combos(search_space))
    elif strategy == "random":
        combos = list(_random_combos(search_space, cfg_tune["n_trials"], seed))
    else:
        raise ValueError(f"Unknown tuning strategy: {strategy!r}")

    results = []
    for idx, combo in enumerate(combos, start=1):
        trial_cfg = _build_trial_config(config, combo, idx)
        print(f"\n{'='*60}")
        print(f"Trial {idx}/{len(combos)}  hyperparams: {combo}")
        print(f"{'='*60}")
        outcome = train(trial_cfg)
        results.append({"combo": combo, "config": trial_cfg, **outcome})

    _print_summary(results)

    best = min(results, key=lambda r: r["best_val_loss"])

    # Re-point the best checkpoint to a stable directory
    import os, shutil
    best_dir = os.path.join(
        config["train"]["checkpoint_dir"],
        f"{config['experiment']['name']}_best_trial",
    )
    src_dir = os.path.join(
        config["train"]["checkpoint_dir"],
        best["config"]["experiment"]["name"],
    )
    if os.path.isdir(best_dir):
        shutil.rmtree(best_dir)
    shutil.copytree(src_dir, best_dir)
    print(f"\nBest trial checkpoint saved to: {best_dir}")

    return {"config": best["config"], "val_loss": best["best_val_loss"], "val_acc": best["best_val_acc"]}


def _print_summary(results: list):
    print(f"\n{'='*60}")
    print("TUNING SUMMARY")
    print(f"{'='*60}")
    header_combo = list(results[0]["combo"].keys())
    col_w = 10
    header = (
        f"{'Trial':>6}  "
        + "  ".join(f"{k:>{col_w}}" for k in header_combo)
        + f"  {'val_loss':>10}  {'val_acc':>10}"
    )
    print(header)
    print("-" * len(header))
    for idx, r in enumerate(results, start=1):
        row = (
            f"{idx:>6}  "
            + "  ".join(f"{str(r['combo'][k]):>{col_w}}" for k in header_combo)
            + f"  {r['best_val_loss']:>10.4f}  {r['best_val_acc']:>10.4f}"
        )
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    best = tune(cfg)
    print(f"\nBest val_loss {best['val_loss']:.4f}  val_acc {best['val_acc']:.4f}")
    print(f"Best hyperparams: {best['config']['model']}  lr={best['config']['train']['learning_rate']}  bs={best['config']['data']['batch_size']}")
