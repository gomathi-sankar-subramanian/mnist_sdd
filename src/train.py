import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn

from src.data import get_dataloaders, load_config
from src.model import MNISTNet


_OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
}


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_epoch(model, loader, criterion, optimizer, device, log_interval, epoch):
    model.train()
    running_loss = 0.0
    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if batch_idx % log_interval == 0:
            avg = running_loss / log_interval
            print(f"  Epoch {epoch}  batch {batch_idx:>5}  train_loss {avg:.4f}")
            running_loss = 0.0


@torch.no_grad()
def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def train(config: dict) -> dict:
    """Run full training. Return dict with keys: best_val_loss, best_val_acc."""
    _seed_everything(config["experiment"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_train = config["train"]

    train_loader, val_loader, _ = get_dataloaders(config)
    model = MNISTNet(config).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer_cls = _OPTIMIZERS[cfg_train["optimizer"]]
    optimizer = optimizer_cls(
        model.parameters(),
        lr=cfg_train["learning_rate"],
        weight_decay=cfg_train["weight_decay"],
    )

    ckpt_dir = os.path.join(cfg_train["checkpoint_dir"], config["experiment"]["name"])
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "best.pt")

    best_val_loss = float("inf")
    best_val_acc = 0.0

    for epoch in range(1, cfg_train["epochs"] + 1):
        _run_epoch(model, train_loader, criterion, optimizer, device,
                   cfg_train["log_interval"], epoch)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:>3}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "config": config,
                    "normalize": config["data"]["normalize"],
                },
                ckpt_path,
            )
            print(f"  -> saved best checkpoint (val_loss {best_val_loss:.4f})")

    return {"best_val_loss": best_val_loss, "best_val_acc": best_val_acc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = train(cfg)
    print(f"\nBest val_loss: {result['best_val_loss']:.4f}  "
          f"Best val_acc:  {result['best_val_acc']:.4f}")
