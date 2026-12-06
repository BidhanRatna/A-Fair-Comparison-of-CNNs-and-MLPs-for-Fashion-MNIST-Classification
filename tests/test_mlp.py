
import torch
from src.mlp import FashionMLP

def test_mlp_output_shape():
    model = FashionMLP(width=128)
    inputs = torch.randn(8, 1, 28, 28)
    outputs = model(inputs)

    assert outputs.shape == (8, 10)
    assert torch.isfinite(outputs).all()

def test_mlp_widths():
    for width in (128, 256):
        model = FashionMLP(width=width)
        outputs = model(torch.randn(2, 1, 28, 28))
        assert outputs.shape == (2, 10)
