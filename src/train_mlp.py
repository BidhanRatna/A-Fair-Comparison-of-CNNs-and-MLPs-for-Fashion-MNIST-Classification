
import torch
from torch import nn
from src.mlp import FashionMLP
from src.data import get_loaders
from src.train_cnn import set_seed, run_epoch

def main():
    seed = 42
    set_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    train_loader, val_loader, _ = get_loaders(
        batch_size=128, split_seed=42, train_seed=seed
    )

    model = FashionMLP(width=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, 4):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )

        print(
            f"Epoch {epoch} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

if __name__ == "__main__":
    main()
