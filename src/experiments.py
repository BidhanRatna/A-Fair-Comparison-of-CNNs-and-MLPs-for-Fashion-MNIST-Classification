
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.cnn import FashionCNN
from src.mlp import FashionMLP
from src.data import get_loaders
from src.train_cnn import run_epoch

CONFIGS = {
    "cnn": {
        "widths": [16, 32],
        "learning_rates": [0.001, 0.0003, 0.0001]
    },
    "mlp": {
        "widths": [128, 256],
        "learning_rates": [0.001, 0.0003, 0.0001]
    }
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

def make_model(model_name, width):
    if model_name == "cnn":
        return FashionCNN(width=width)
    return FashionMLP(width=width)

def train_configuration(model_name, width, lr, seed, epochs, device):
    set_seed(seed)

    train_loader, val_loader, _ = get_loaders(
        batch_size=128,
        split_seed=42,
        train_seed=seed
    )

    model = make_model(model_name, width).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = -1.0
    best_epoch = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch

        print(
            f"{model_name.upper()} width={width} lr={lr} "
            f"epoch={epoch}/{epochs} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}",
            flush=True
        )

    synchronize(device)
    duration = time.perf_counter() - start

    return {
        "model": model_name,
        "width": width,
        "learning_rate": lr,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": duration
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "mlp"], required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    output = Path("results") / f"{args.model}_tuning.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "model", "width", "learning_rate", "seed",
        "epochs", "best_epoch", "best_val_accuracy",
        "parameters", "training_seconds"
    ]

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for lr in CONFIGS[args.model]["learning_rates"]:
            for width in CONFIGS[args.model]["widths"]:
                result = train_configuration(
                    args.model, width, lr, args.seed, args.epochs, device
                )
                writer.writerow(result)
                file.flush()

    print(f"Saved results to {output}")

if __name__ == "__main__":
    main()
