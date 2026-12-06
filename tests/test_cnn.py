import torch
from src.cnn import FashionCNN

def test_cnn_output_shape():
    model = FashionCNN(width=32)
    inputs = torch.randn(8, 1, 28, 28)
    outputs = model(inputs)

    assert outputs.shape == (8, 10)
    assert torch.isfinite(outputs).all()

def test_cnn_widths():
    for width in (16, 32):
        model = FashionCNN(width=width)
        outputs = model(torch.randn(2, 1, 28, 28))
        assert outputs.shape == (2, 10)