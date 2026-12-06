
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

SEEDS = [42, 123, 2026]
CONFIGS = {
    "mlp": {"width": 256, "lr": 0.001},
    "cnn": {"width": 32, "lr": 0.001}
}
OUTPUT = Path("results/final")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

def evaluate_test(model, loader, device):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(1).cpu().numpy())
            targets.append(labels.numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    accuracy = float(np.mean(predictions == targets))

    return accuracy, predictions, targets

def train_final(model_name, seed, device):
    set_seed(seed)

    config = CONFIGS[model_name]
    train_loader, val_loader, test_loader = get_loaders(
        batch_size=128,
        split_seed=42,
        train_seed=seed
    )

    if model_name == "cnn":
        model = FashionCNN(width=config["width"])
    else:
        model = FashionMLP(width=config["width"])

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"]
    )

    best_accuracy = -1.0
    best_epoch = 0
    best_state = None

    synchronize(device)
    start = time.perf_counter()

    for epoch in range(1, 16):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"{model_name.upper()} seed={seed} "
            f"epoch={epoch} train={train_acc:.4f} "
            f"val={val_acc:.4f}",
            flush=True
        )

    synchronize(device)
    training_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save(
        best_state,
        checkpoint_dir / f"{model_name}_seed{seed}.pt"
    )

    test_acc, predictions, targets = evaluate_test(
        model, test_loader, device
    )

    np.savez_compressed(
        OUTPUT / f"{model_name}_seed{seed}_predictions.npz",
        predictions=predictions,
        targets=targets
    )

    return {
        "model": model_name,
        "seed": seed,
        "width": config["width"],
        "learning_rate": config["lr"],
        "best_epoch": best_epoch,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test_acc,
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "training_seconds": training_seconds
    }

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    results = []

    for model_name in ("mlp", "cnn"):
        for seed in SEEDS:
            result = train_final(model_name, seed, device)
            results.append(result)

            print(
                f"FINAL {model_name.upper()} seed={seed} "
                f"test_accuracy={result['test_accuracy']:.4f}"
            )

    output_file = OUTPUT / "final_metrics.csv"

    with output_file.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    for model_name in ("mlp", "cnn"):
        accuracies = np.array([
            row["test_accuracy"]
            for row in results
            if row["model"] == model_name
        ])

        print(
            f"{model_name.upper()}: "
            f"mean={accuracies.mean():.4f}, "
            f"std={accuracies.std(ddof=1):.4f}"
        )

    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
