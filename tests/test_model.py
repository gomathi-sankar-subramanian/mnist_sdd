import torch
import torch.nn as nn
import pytest

from src.model import MNISTNet


def make_config(hidden_dims, activation="relu", dropout=0.0):
    return {"model": {"hidden_dims": hidden_dims, "activation": activation, "dropout": dropout}}


def test_output_shape_4d():
    model = MNISTNet(make_config([256, 128]))
    x = torch.randn(8, 1, 28, 28)
    assert model(x).shape == (8, 10)


def test_output_shape_flat():
    model = MNISTNet(make_config([256, 128]))
    x = torch.randn(8, 784)
    assert model(x).shape == (8, 10)


def test_single_hidden_layer():
    model = MNISTNet(make_config([128]))
    assert model(torch.randn(4, 1, 28, 28)).shape == (4, 10)


def test_three_hidden_layers():
    model = MNISTNet(make_config([512, 256, 128]))
    assert model(torch.randn(4, 784)).shape == (4, 10)


def test_no_dropout_when_zero():
    model = MNISTNet(make_config([256], dropout=0.0))
    has_dropout = any(isinstance(m, nn.Dropout) for m in model.net)
    assert not has_dropout


def test_dropout_present_when_nonzero():
    model = MNISTNet(make_config([256], dropout=0.3))
    has_dropout = any(isinstance(m, nn.Dropout) for m in model.net)
    assert has_dropout


def test_dropout_not_applied_in_eval():
    model = MNISTNet(make_config([256], dropout=0.5))
    model.eval()
    x = torch.randn(16, 784)
    with torch.no_grad():
        out_a = model(x)
        out_b = model(x)
    assert torch.equal(out_a, out_b)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_activations(activation):
    model = MNISTNet(make_config([64], activation=activation))
    out = model(torch.randn(4, 784))
    assert out.shape == (4, 10)


def test_no_activation_on_output():
    # Output layer must be the last module and must be Linear (no activation after it)
    model = MNISTNet(make_config([64]))
    assert isinstance(list(model.net.children())[-1], nn.Linear)
