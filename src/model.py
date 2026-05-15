import torch
import torch.nn as nn


_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


class MNISTNet(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        cfg = config["model"]
        hidden_dims = cfg["hidden_dims"]
        dropout_p = cfg["dropout"]
        activation_cls = _ACTIVATIONS[cfg["activation"]]

        dims = [784] + hidden_dims
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(activation_cls())
            if dropout_p > 0.0:
                layers.append(nn.Dropout(p=dropout_p))

        layers.append(nn.Linear(dims[-1], 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 28, 28) or (B, 784) → logits (B, 10)."""
        if x.dim() == 4:
            x = x.flatten(start_dim=1)
        return self.net(x)
