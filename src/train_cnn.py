import random
import numpy as np
import torch
from torch import nn
from src.cnn import FashionCNN
from src.data import get_loaders

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total

def main():
    seed = 42
    set_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    train_loader, val_loader, _ = get_loaders(seed=seed)
    model = FashionCNN(width=32).to(device)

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