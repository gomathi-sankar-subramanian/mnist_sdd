import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_transform(config: dict) -> transforms.Compose:
    """Return the canonical ToTensor → Normalize transform from config["data"]["normalize"]."""
    norm = config["data"]["normalize"]
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[norm["mean"]], std=[norm["std"]]),
    ])


def get_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader)."""
    cfg = config["data"]
    seed = config["experiment"]["seed"]

    transform = build_transform(config)

    full_train = datasets.MNIST(root=cfg["root"], train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=cfg["root"], train=False, download=True, transform=transform)

    n_val = int(len(full_train) * cfg["val_split"])
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=generator)

    loader_kwargs = {"batch_size": cfg["batch_size"], "num_workers": cfg["num_workers"]}

    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    print(f"Train batches : {len(train_loader)}  ({len(train_loader.dataset)} samples)")
    print(f"Val batches   : {len(val_loader)}  ({len(val_loader.dataset)} samples)")
    print(f"Test batches  : {len(test_loader)}  ({len(test_loader.dataset)} samples)")

    x, y = next(iter(train_loader))
    print(f"Batch shape   : {x.shape}  labels shape: {y.shape}")
