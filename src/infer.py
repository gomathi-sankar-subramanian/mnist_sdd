import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.data import build_transform, load_config
from src.model import MNISTNet


def load_model_and_transform(config: dict) -> tuple[MNISTNet, transforms.Compose]:
    """Load model and rebuild the training transform from the checkpoint.
    Checkpoint path read from config["infer"]["checkpoint"].
    Returns (model_in_eval_mode, transform)."""
    ckpt_path = config["infer"]["checkpoint"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MNISTNet(ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    transform = build_transform(ckpt["config"])
    return model, transform


@torch.no_grad()
def predict(model: MNISTNet, image: torch.Tensor) -> tuple[int, list[float]]:
    """image: (1, 28, 28) or (1, 784) normalised tensor → (predicted_label, probabilities)."""
    x = image.unsqueeze(0) if image.dim() == 3 else image
    probs = F.softmax(model(x), dim=1).squeeze(0)  # (10,)
    label = int(probs.argmax().item())
    return label, probs.tolist()


def predict_from_file(config: dict, image_path: str) -> tuple[int, list[float]]:
    """Load a PNG/JPG, apply the checkpoint's own transform, and run predict."""
    model, transform = load_model_and_transform(config)
    image = transform(
        Image.open(image_path).convert("L").resize((28, 28))
    )  # (1, 28, 28), normalised
    return predict(model, image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    label, probs = predict_from_file(cfg, args.image)
    print(f"Predicted digit : {label}")
    print(f"Confidence      : {probs[label]:.4f}")
    print(f"All probs       : {[f'{p:.3f}' for p in probs]}")
