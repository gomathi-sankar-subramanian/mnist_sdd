"""Produce a single PNG with training/validation/test curves and per-class
classification metrics for the MNIST dense baseline.

Run from repo root:
    python -m scripts.make_metrics_plot --config config.yaml \
        --checkpoint runs/baseline/best.pt --out runs/baseline/metrics.png

The per-epoch validation curve is sourced from `results.md` (no per-epoch
log was persisted during training). Train / val / test point metrics and the
test-set confusion matrix are computed from the checkpoint on the fly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.data import get_dataloaders, load_config
from src.model import MNISTNet


# Per-epoch validation curve transcribed from results.md (baseline run).
VAL_CURVE = [
    (1,  0.1740, 0.9495),
    (2,  0.1133, 0.9660),
    (3,  0.0957, 0.9722),
    (4,  0.0793, 0.9740),   # best
    (5,  0.0873, 0.9745),
    (6,  0.0867, 0.9740),
    (7,  0.0851, 0.9767),
    (8,  0.1066, 0.9680),
    (9,  0.0865, 0.9767),
    (10, 0.1029, 0.9765),
    (11, 0.0877, 0.9782),
    (12, 0.0983, 0.9773),
    (13, 0.0944, 0.9780),
    (14, 0.1050, 0.9758),
    (15, 0.1126, 0.9767),
    (16, 0.1136, 0.9732),
    (17, 0.1052, 0.9790),
    (18, 0.0953, 0.9800),
    (19, 0.0939, 0.9807),
    (20, 0.1211, 0.9770),
]
BEST_EPOCH = 4


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, criterion) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, n = 0.0, 0
    preds_all, targets_all = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(y.cpu().numpy())
        n += len(y)
    preds = np.concatenate(preds_all)
    targets = np.concatenate(targets_all)
    acc = float((preds == targets).mean())
    return total_loss / n, acc, preds, targets


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, n_classes: int = 10) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)         # true counts per class
    predicted = cm.sum(axis=0).astype(np.float64)       # predicted counts per class
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def make_figure(
    val_curve: list[tuple[int, float, float]],
    train_loss: float, train_acc: float,
    val_loss: float, val_acc: float,
    test_loss: float, test_acc: float,
    cm: np.ndarray,
    out_path: Path,
) -> None:
    epochs = [e for e, _, _ in val_curve]
    v_loss = [l for _, l, _ in val_curve]
    v_acc = [a for _, _, a in val_curve]

    precision, recall, f1 = per_class_prf(cm)
    classes = np.arange(cm.shape[0])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"MNIST Dense Baseline — Train {train_acc*100:.2f}% · "
        f"Val {val_acc*100:.2f}% · Test {test_acc*100:.2f}%",
        fontsize=14, fontweight="bold",
    )

    # --- (0,0) Loss curves -------------------------------------------------
    ax = axes[0, 0]
    ax.plot(epochs, v_loss, "o-", color="tab:blue", label="Val loss (per epoch)")
    ax.axhline(train_loss, color="tab:green", linestyle="--",
               label=f"Train loss @ best ckpt = {train_loss:.4f}")
    ax.axhline(test_loss, color="tab:red", linestyle="--",
               label=f"Test loss @ best ckpt = {test_loss:.4f}")
    ax.axvline(BEST_EPOCH, color="grey", linestyle=":", alpha=0.7)
    ax.scatter([BEST_EPOCH], [v_loss[BEST_EPOCH - 1]], color="black",
               zorder=5, label=f"Best epoch ({BEST_EPOCH})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Loss curves")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    # --- (0,1) Accuracy curves --------------------------------------------
    ax = axes[0, 1]
    ax.plot(epochs, [a * 100 for a in v_acc], "o-", color="tab:blue",
            label="Val acc (per epoch)")
    ax.axhline(train_acc * 100, color="tab:green", linestyle="--",
               label=f"Train acc @ best = {train_acc*100:.2f}%")
    ax.axhline(test_acc * 100, color="tab:red", linestyle="--",
               label=f"Test acc @ best = {test_acc*100:.2f}%")
    ax.axvline(BEST_EPOCH, color="grey", linestyle=":", alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy curves")
    ax.set_ylim(94.0, 100.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    # --- (1,0) Per-class precision / recall / F1 --------------------------
    ax = axes[1, 0]
    width = 0.27
    x = classes.astype(float)
    ax.bar(x - width, precision, width, label="Precision", color="tab:blue")
    ax.bar(x,         recall,    width, label="Recall",    color="tab:orange")
    ax.bar(x + width, f1,        width, label="F1",        color="tab:green")
    ax.set_xticks(classes)
    ax.set_xlabel("Digit class")
    ax.set_ylabel("Score")
    ax.set_ylim(0.93, 1.005)
    ax.set_title("Per-class precision / recall / F1 (test set)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    # --- (1,1) Confusion matrix heatmap -----------------------------------
    ax = axes[1, 1]
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(classes)
    ax.set_yticks(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (row-normalised, test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            if count == 0:
                continue
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(count), ha="center", va="center",
                    color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised frequency")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default="runs/baseline/best.pt")
    parser.add_argument("--out", default="runs/baseline/metrics.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # Use the config that produced the checkpoint, if it's bundled, to be safe.
    ckpt_cfg = ckpt.get("config", cfg)

    model = MNISTNet(ckpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_loader, val_loader, test_loader = get_dataloaders(ckpt_cfg)
    criterion = nn.CrossEntropyLoss()

    print("Evaluating train split...")
    train_loss, train_acc, _, _ = evaluate(model, train_loader, device, criterion)
    print(f"  train  loss={train_loss:.4f}  acc={train_acc*100:.2f}%")

    print("Evaluating val split...")
    val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)
    print(f"  val    loss={val_loss:.4f}  acc={val_acc*100:.2f}%")

    print("Evaluating test split...")
    test_loss, test_acc, test_preds, test_targets = evaluate(
        model, test_loader, device, criterion
    )
    print(f"  test   loss={test_loss:.4f}  acc={test_acc*100:.2f}%")

    cm = confusion_matrix(test_preds, test_targets)
    make_figure(
        VAL_CURVE,
        train_loss, train_acc,
        val_loss, val_acc,
        test_loss, test_acc,
        cm,
        Path(args.out),
    )


if __name__ == "__main__":
    main()
