# MNIST Handwritten Digit Recognition — Claude Code Guide

## Project Overview

Spec-driven implementation of a dense neural network for MNIST digit classification (0–9) using Python and PyTorch. Development follows the spec in `SPEC.md`.

## Tech Stack

- **Language**: Python 3.10+
- **Framework**: PyTorch
- **Config**: YAML (single `config.yaml` controls all pipelines)
- **Data**: MNIST via `torchvision.datasets`

## Project Structure (target)

```
.
├── CLAUDE.md
├── SPEC.md
├── config.yaml               # single source of truth for all settings
├── src/
│   ├── data.py               # data loading pipeline
│   ├── model.py              # dense network definition
│   ├── train.py              # training + validation pipeline
│   ├── infer.py              # inference pipeline
│   └── tune.py               # hyperparameter tuning pipeline
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_train.py
│   └── test_infer.py
└── runs/                     # training artifacts (gitignored)
```

## Development Workflow

1. Read `SPEC.md` before writing any module — each section maps to a source file.
2. Implement one pipeline at a time; run its tests before moving on.
3. All tuneable values (learning rate, batch size, hidden dims, etc.) must come from `config.yaml`, never hardcoded.
4. Do not add features, abstractions, or error handling beyond what the spec requires.

## Commands

```bash
# Install dependencies
pip install torch torchvision pyyaml

# Train
python -m src.train --config config.yaml

# Infer on a single image
python -m src.infer --config config.yaml --image path/to/image.png

# Hyperparameter tuning
python -m src.tune --config config.yaml

# Run tests
pytest tests/
```

## Key Conventions

- Config is loaded once and passed as a plain dict or dataclass — no global state.
- Model input: flattened 784-dim vector (28×28 grayscale, normalised to [0,1]).
- Model output: 10-class logits (CrossEntropyLoss handles softmax).
- Checkpoints saved to `runs/<experiment_name>/`.
- Validation split is taken from the training set (no separate validation download needed).
