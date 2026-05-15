# MNIST Dense Neural Network (SDD)

A spec-driven, fully config-controlled implementation of an MNIST digit
classifier built on a dense (fully-connected) neural network in PyTorch.
Every pipeline — data, model, training, inference, tuning — is governed
by a single `config.yaml`, with no hidden defaults.

**Baseline result:** **97.65% test accuracy** (235,146 params, best epoch 4,
Adam @ lr=1e-3, hidden=[256, 128]).

---

## Highlights

- **Single source of truth** — every knob lives in `config.yaml`; no
  pipeline imports another pipeline's defaults.
- **Train/infer parity** — the inference transform is rebuilt from the
  normalization stats stored *inside the checkpoint*, eliminating
  train/infer drift.
- **Reproducible** — `torch`, `numpy`, and `random` are all seeded from
  `config["experiment"]["seed"]`.
- **49 tests** across all five pipelines (`pytest -q`).
- **Hyperparameter tuning** — grid or random search driven entirely from
  `config["tune"]`.

---

## Project Layout

```
gomathis_mnist_sdd/
├── config.yaml                 # single source of truth
├── SPEC.md                     # full pipeline specification
├── results.md                  # baseline + ablation results
├── src/
│   ├── data.py                 # MNIST download, split, normalize, DataLoaders
│   ├── model.py                # MNISTNet (configurable dense net)
│   ├── train.py                # training loop + best-checkpoint saving
│   ├── infer.py                # single-image and batch inference
│   └── tune.py                 # grid / random hyperparameter search
├── tests/                      # pytest suite (data, model, train, infer, tune)
├── scripts/
│   └── make_metrics_plot.py    # generates the metrics PNG
├── sample_images/              # one PNG per digit (0–9) for sanity inference
├── runs/                       # checkpoints + per-run artefacts
│   └── baseline/
│       ├── best.pt
│       └── metrics.png         # training curves + per-class metrics
└── data/                       # downloaded MNIST (gitignored)
```

---

## Installation

Requires Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision pyyaml numpy matplotlib pytest pillow
```

> MNIST is downloaded automatically to `./data/` on first run.

---

## Quick Start

```bash
# 1. Train the baseline (writes runs/baseline/best.pt)
python -m src.train --config config.yaml

# 2. Run inference on one of the sample digits
python -m src.infer --config config.yaml --image sample_images/digit_7.png

# 3. Generate the metrics PNG (training curves + per-class scores)
python -m scripts.make_metrics_plot \
    --config config.yaml \
    --checkpoint runs/baseline/best.pt \
    --out runs/baseline/metrics.png

# 4. Hyperparameter search
python -m src.tune --config config.yaml
```

---

## Configuration

All behaviour is controlled through `config.yaml`. Key sections:

| Section | Purpose |
|---|---|
| `experiment` | Run name, seed |
| `data` | MNIST root, val split, batch size, normalize mean/std |
| `model` | Hidden layer widths, activation, dropout |
| `train` | Epochs, LR, optimizer, weight decay, checkpoint dir |
| `infer` | Path to checkpoint to load for inference |
| `tune` | Strategy (`grid`/`random`), n_trials, search space |

See `SPEC.md` for the full schema and contracts each pipeline must honour.

---

## Architecture

```
Input (1, 28, 28)
  → flatten to 784
  → Linear(784, 256) → ReLU
  → Linear(256, 128) → ReLU
  → Linear(128, 10)            # raw logits
```

- Loss: `nn.CrossEntropyLoss()` (no softmax in the model — logits only).
- Optimizer: Adam (`lr=1e-3`, `weight_decay=0`) by default.
- Best checkpoint is selected by **lowest validation loss**.

---

## Results (baseline)

| Split | Loss | Accuracy |
|---|---|---|
| Train | 0.0307 | 99.07% |
| Validation | 0.0832 | 97.42% |
| **Test** | **0.0735** | **97.65%** |

- **Best epoch:** 4 (out of 20).
- **Hardest class:** 8 (95.89%) — some confusion with 3 and 9.
- **Easiest class:** 0 (99.29%).

A normalize / no-normalize ablation, per-class scores, and per-image
sanity-check results live in `results.md`. The combined plot is at
`runs/baseline/metrics.png`.

---

## Running the Tests

```bash
pytest -q
```

The suite covers:

- **`test_data.py`** — split sizes, batch shapes, normalisation regression.
- **`test_model.py`** — forward-pass shapes, dropout toggling, both input shapes.
- **`test_train.py`** — 1-epoch training completes; checkpoint contains required keys.
- **`test_infer.py`** — predict returns a valid label and a probability simplex; transform comes from the checkpoint, not the calling config.
- **`test_tune.py`** — trial enumeration and best-trial selection.

A `conftest.py` enforces that training runs before inference tests so the
sample checkpoint exists.

---

## Reproducibility

- All RNGs (`torch`, `numpy`, `random`) seed from `config["experiment"]["seed"]`.
- The train/val split uses a seeded `torch.Generator`, so re-runs produce
  identical splits.
- Checkpoints embed the full training config and normalize stats; you can
  reproduce inference exactly from any saved `.pt` alone.

---

## Out of Scope

By design, this project does **not** include:

- Convolutional or attention-based architectures.
- Data augmentation.
- Mixed-precision or multi-GPU training.
- External experiment tracking (MLflow, W&B, etc.).

See `SPEC.md §9` for the rationale.

---

## License

For academic / coursework use (IISc Deep Learning course).
