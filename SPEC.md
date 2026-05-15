# SPEC — MNIST Dense Neural Network

**Status**: Draft  
**Last updated**: 2026-05-15  
**Changelog**: Added normalization to data pipeline; inference transform now derived from checkpoint; normalization stats persisted in checkpoint.

---

## 0. Guiding Principles

- All pipeline behaviour is controlled exclusively through `config.yaml`.
- No pipeline imports from another pipeline (data → model → train; infer and tune compose these).
- Randomness is seeded from config so experiments are reproducible.

---

## 1. Configuration (`config.yaml`)

The config file is the single source of truth. Every tuneable knob lives here.

### 1.1 Schema

```yaml
experiment:
  name: "baseline"        # used as the run directory name
  seed: 42

data:
  root: "./data"           # where torchvision downloads MNIST
  val_split: 0.1           # fraction of training set used for validation
  batch_size: 64
  num_workers: 2
  normalize:
    mean: 0.1307           # MNIST per-channel mean (post ToTensor)
    std: 0.3081            # MNIST per-channel std  (post ToTensor)

model:
  hidden_dims: [256, 128]  # list of hidden layer sizes (≥1 element)
  activation: "relu"       # relu | tanh | sigmoid
  dropout: 0.0             # dropout probability (0.0 = disabled)

train:
  epochs: 20
  learning_rate: 1e-3
  weight_decay: 0.0
  optimizer: "adam"        # adam | sgd
  checkpoint_dir: "./runs"
  log_interval: 100        # log every N batches

infer:
  checkpoint: ""           # path to a saved .pt checkpoint

tune:
  strategy: "grid"         # grid | random
  n_trials: 20             # used only for random strategy
  search_space:
    learning_rate: [1e-4, 1e-3, 1e-2]
    hidden_dims: [[128], [256, 128], [512, 256, 128]]
    dropout: [0.0, 0.3, 0.5]
    batch_size: [32, 64, 128]
```

### 1.2 Loading Rules

- `load_config(path) -> dict` reads YAML and returns a plain nested dict.
- Callers validate only the keys they use; no global schema validation required.

---

## 2. Data Loading Pipeline (`src/data.py`)

### 2.1 Responsibilities

- Download MNIST if not already present at `config["data"]["root"]`.
- Split the official 60 000-sample training set into train/val subsets using `val_split`.
- Return `DataLoader` objects for train, val, and test splits.

### 2.2 Interface

```python
def build_transform(config: dict) -> transforms.Compose:
    """Return the canonical ToTensor → Normalize transform from config["data"]["normalize"]."""

def get_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader)."""
```

### 2.3 Transforms

All three splits (train, val, test) apply the **same** transform, in this order:

1. `ToTensor` — scales pixel values from `[0, 255]` to `[0.0, 1.0]`.
2. `Normalize(mean=[config["data"]["normalize"]["mean"]], std=[config["data"]["normalize"]["std"]])` — centres and scales each channel.

With MNIST's canonical stats (`mean=0.1307, std=0.3081`), normalised pixel values are approximately zero-centred.

`build_transform` is the single place this pipeline is constructed. Both `get_dataloaders` and `infer.py` must call it (the latter via the checkpoint config) — no inline transform definitions elsewhere.

Images are flattened to a 784-dim vector inside the model's `forward`, not in the transform.

### 2.4 Constraints

- Train/val split must respect the global seed.
- Test loader uses the official MNIST test set (10 000 samples) unchanged.
- **All three splits use the same `build_transform` output** — no per-split transform divergence.

---

## 3. Model (`src/model.py`)

### 3.1 Architecture

Fully-connected (dense) network:

```
Input (784)
  → Linear(784, hidden_dims[0]) → Activation → Dropout
  → Linear(hidden_dims[i], hidden_dims[i+1]) → Activation → Dropout  [for each pair]
  → Linear(hidden_dims[-1], 10)
  (no activation on output layer)
```

### 3.2 Interface

```python
class MNISTNet(nn.Module):
    def __init__(self, config: dict): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 28, 28) or (B, 784) → returns logits (B, 10)."""
```

### 3.3 Activation Map

| Config value | PyTorch layer |
|---|---|
| `relu` | `nn.ReLU()` |
| `tanh` | `nn.Tanh()` |
| `sigmoid` | `nn.Sigmoid()` |

### 3.4 Constraints

- If `dropout == 0.0`, no `Dropout` layer is inserted.
- `forward` must accept both `(B, 1, 28, 28)` and `(B, 784)` tensors (flatten internally).

---

## 4. Training & Validation Pipeline (`src/train.py`)

### 4.1 Responsibilities

- Instantiate model, optimizer, and loss from config.
- Run training loop for `epochs` epochs.
- After each epoch, compute val loss and val accuracy.
- Save the best checkpoint (lowest val loss) to `{checkpoint_dir}/{experiment_name}/best.pt`.
- Print/log train loss per `log_interval` batches and epoch-level val metrics.

### 4.2 Interface

```python
def train(config: dict) -> dict:
    """Run full training. Return dict with keys: best_val_loss, best_val_acc."""
```

### 4.3 Checkpoint Format

```python
{
    "epoch": int,
    "model_state_dict": ...,
    "optimizer_state_dict": ...,
    "val_loss": float,
    "val_acc": float,
    "config": dict,           # full training config, including data.normalize stats
    "normalize": {            # copied from config["data"]["normalize"] for fast access
        "mean": float,
        "std": float,
    },
}
```

The `normalize` key is stored at the top level so inference code can read it without navigating the full config dict. Its values must equal `config["data"]["normalize"]` — they are never set independently.

### 4.4 Optimizer Map

| Config value | PyTorch class |
|---|---|
| `adam` | `torch.optim.Adam` |
| `sgd` | `torch.optim.SGD` |

### 4.5 Loss

`nn.CrossEntropyLoss()` — operates on raw logits, no softmax needed in the model.

### 4.6 Constraints

- Seed `torch`, `random`, and `numpy` from `config["experiment"]["seed"]` at the start.
- Do not load/resume from a checkpoint during training (fresh start only).

---

## 5. Inference Pipeline (`src/infer.py`)

### 5.1 Responsibilities

- Load a saved checkpoint.
- Accept a single image (file path) or a batch tensor.
- Return the predicted class label(s) and confidence scores.

### 5.2 Interface

```python
def load_model_and_transform(config: dict) -> tuple[MNISTNet, transforms.Compose]:
    """Load model weights and rebuild the training transform from the checkpoint.
    Checkpoint path read from config["infer"]["checkpoint"].
    Returns (model_in_eval_mode, transform)."""

def predict(model: MNISTNet, image: torch.Tensor) -> tuple[int, list[float]]:
    """image: (1, 28, 28) or (1, 784) tensor (already normalised).
    Returns (predicted_label, softmax_probabilities)."""

def predict_from_file(config: dict, image_path: str) -> tuple[int, list[float]]:
    """Load a PNG/JPG, apply the checkpoint's own transform, and run predict."""
```

### 5.3 Preprocessing (for file input)

`predict_from_file` must apply **exactly the same transform that was used during training**. It reconstructs that transform from the `normalize` key stored in the checkpoint, via `build_transform` from `src.data`:

1. Open with PIL, convert to grayscale (`L` mode).
2. Resize to 28×28.
3. Apply `build_transform(ckpt["config"])` — which is `ToTensor → Normalize(ckpt["normalize"]["mean"], ckpt["normalize"]["std"])`.

Under no circumstances may `infer.py` define its own normalization constants or call `ToTensor` in isolation.

### 5.4 Constraints

- Model must be set to `eval()` mode; no gradients computed.
- `infer.py` must work independently of `train.py` (only imports `model.py` and `data.build_transform`).
- **The transform is always derived from the checkpoint** — the calling config is only used to locate the checkpoint file, never for transform parameters.

---

## 6. Hyperparameter Tuning Pipeline (`src/tune.py`)

### 6.1 Responsibilities

- Enumerate or sample hyperparameter combinations from `config["tune"]["search_space"]`.
- For each trial, override the relevant config keys and call `train(trial_config)`.
- Collect results and report the best configuration.

### 6.2 Interface

```python
def tune(config: dict) -> dict:
    """Run all trials. Return best_config with keys: config, val_loss, val_acc."""
```

### 6.3 Strategy Behaviour

| Strategy | Behaviour |
|---|---|
| `grid` | Cartesian product of all lists in `search_space`; ignores `n_trials`. |
| `random` | Sample `n_trials` combinations uniformly at random (with seed). |

### 6.4 Trial Config Construction

For each trial, start from a deep copy of the base config and override only the keys that appear in `search_space`. Keys map directly to their config path:

| Search space key | Config path overridden |
|---|---|
| `learning_rate` | `config["train"]["learning_rate"]` |
| `hidden_dims` | `config["model"]["hidden_dims"]` |
| `dropout` | `config["model"]["dropout"]` |
| `batch_size` | `config["data"]["batch_size"]` |

### 6.5 Output

- Print a summary table of all trials (trial index, hyperparams, val_loss, val_acc).
- Save the best checkpoint under `{checkpoint_dir}/{experiment_name}_best_trial/`.

### 6.6 Constraints

- Each trial is a fully independent run (fresh model, fresh dataloaders).
- Tuning does not run on the test set; test evaluation is a separate step.

---

## 7. Entry Points

Each pipeline is runnable as a module:

```bash
python -m src.train  --config config.yaml
python -m src.infer  --config config.yaml --image <path>
python -m src.tune   --config config.yaml
```

All entry points use `argparse` and delegate immediately to the pipeline function.

---

## 8. Testing Requirements

| Test file | What it covers |
|---|---|
| `tests/test_data.py` | DataLoaders return correct shapes, split sizes sum correctly, **normalisation regression** |
| `tests/test_model.py` | Forward pass shape `(B,10)`, accepts both input shapes, dropout toggled correctly |
| `tests/test_train.py` | Training loop runs for 1 epoch without error; checkpoint file is created; **checkpoint contains `normalize` key** |
| `tests/test_infer.py` | `predict` returns valid label in [0,9] and probabilities that sum to 1; **transform read from checkpoint, not from calling config** |

### 8.1 Normalisation regression test (required in `test_data.py`)

```python
def test_normalized_mean_near_zero():
    """After ToTensor → Normalize(0.1307, 0.3081), batch mean must be within 0.1 of 0."""
    train_loader, _, _ = get_dataloaders(BASE_CONFIG)
    x, _ = next(iter(train_loader))
    assert abs(x.mean().item()) < 0.1
```

This test must fail if `Normalize` is omitted from the transform.

---

## 9. Out of Scope

- Convolutional layers, attention, or any non-dense architecture.
- Data augmentation.
- Mixed-precision training.
- Multi-GPU training.
- Experiment tracking tools (MLflow, W&B, etc.).
