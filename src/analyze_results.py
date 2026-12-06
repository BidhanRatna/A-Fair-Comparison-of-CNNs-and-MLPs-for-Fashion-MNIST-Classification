
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/final")
FIGURES = ROOT / "figures"
SEEDS = [42, 123, 2026]
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker",
    "Bag", "Ankle boot"
]

def save_csv(filename, rows):
    if not rows:
        return
    with (ROOT / filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load_predictions(model, seed):
    path = ROOT / f"{model}_seed{seed}_predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        predictions = data["predictions"].astype(int)
        targets = data["targets"].astype(int)
    if predictions.shape != (10000,) or targets.shape != (10000,):
        raise ValueError(f"Unexpected prediction shape: {path}")
    if np.any((predictions < 0) | (predictions > 9)):
        raise ValueError(f"Invalid predicted class: {path}")
    if np.any((targets < 0) | (targets > 9)):
        raise ValueError(f"Invalid target class: {path}")
    return predictions, targets

def paired_bootstrap(mlp, cnn, targets, seed, repetitions=5000):
    rng = np.random.default_rng(seed)
    mlp_correct = (mlp == targets).astype(float)
    cnn_correct = (cnn == targets).astype(float)
    differences = cnn_correct - mlp_correct
    observed = float(differences.mean())
    samples = np.empty(repetitions)

    for start in range(0, repetitions, 100):
        count = min(100, repetitions - start)
        indices = rng.integers(
            0, len(targets), size=(count, len(targets))
        )
        samples[start:start + count] = differences[indices].mean(axis=1)

    lower, upper = np.percentile(samples, [2.5, 97.5])
    return observed, float(lower), float(upper)

def confusion_matrix(targets, predictions):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    return matrix

def plot_confusion(matrix, model):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Greys", interpolation="nearest")
    ax.set_xticks(range(10), CLASSES, rotation=55, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"{model.upper()} confusion matrix (seed 42)")

    threshold = matrix.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center", va="center", fontsize=7,
                color="white" if matrix[i, j] > threshold else "black"
            )

    fig.tight_layout()
    fig.savefig(FIGURES / f"{model}_confusion.png", dpi=200)
    fig.savefig(FIGURES / f"{model}_confusion.pdf")
    plt.close(fig)

def plot_per_class(rows):
    names = [row["class"] for row in rows]
    mlp = [row["mlp_accuracy"] * 100 for row in rows]
    cnn = [row["cnn_accuracy"] * 100 for row in rows]
    positions = np.arange(10)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        positions - 0.2, mlp, 0.4,
        color="white", edgecolor="black", hatch="//", label="MLP"
    )
    ax.barh(
        positions + 0.2, cnn, 0.4,
        color="0.45", edgecolor="black", label="CNN"
    )
    ax.set_yticks(positions, names)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("Per-class test accuracy (seed 42)")
    ax.legend()
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_accuracy.png", dpi=200)
    fig.savefig(FIGURES / "per_class_accuracy.pdf")
    plt.close(fig)

def plot_seed_results(accuracies):
    fig, ax = plt.subplots(figsize=(7, 5))

    for index, model in enumerate(("mlp", "cnn")):
        values = np.array(accuracies[model]) * 100
        position = index + 1
        mean = values.mean()
        std = values.std(ddof=1)

        ax.scatter(
            np.full(len(values), position), values,
            marker="o" if model == "mlp" else "s",
            color="black" if model == "mlp" else "0.55",
            zorder=3
        )
        ax.errorbar(
            position, mean, yerr=std,
            fmt="D", color="black", capsize=7,
            markersize=8, zorder=4
        )

    ax.set_xticks([1, 2], ["MLP", "CNN"])
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(85, 95)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Mean accuracy and seed variation (n=3)")
    ax.grid(axis="y", linestyle=":", color="0.75")
    fig.tight_layout()
    fig.savefig(FIGURES / "seed_accuracy.png", dpi=200)
    fig.savefig(FIGURES / "seed_accuracy.pdf")
    plt.close(fig)

def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    records = {}
    accuracies = {"mlp": [], "cnn": []}
    bootstrap_rows = []
    summary_rows = []

    expected_targets = None

    for seed in SEEDS:
        mlp, targets = load_predictions("mlp", seed)
        cnn, cnn_targets = load_predictions("cnn", seed)

        if not np.array_equal(targets, cnn_targets):
            raise ValueError(f"Target mismatch for seed {seed}")

        if expected_targets is not None:
            if not np.array_equal(targets, expected_targets):
                raise ValueError(f"Test order mismatch for seed {seed}")

        expected_targets = targets.copy()
        records[seed] = (mlp, cnn, targets)

        for name, predictions in (("mlp", mlp), ("cnn", cnn)):
            accuracies[name].append(
                float(np.mean(predictions == targets))
            )

        difference, lower, upper = paired_bootstrap(
            mlp, cnn, targets, seed
        )

        bootstrap_rows.append({
            "seed": seed,
            "cnn_minus_mlp": difference,
            "ci_lower": lower,
            "ci_upper": upper,
            "bootstrap_repetitions": 5000
        })

    for name in ("mlp", "cnn"):
        values = np.array(accuracies[name])
        summary_rows.append({
            "model": name,
            "mean_accuracy": float(values.mean()),
            "std_accuracy": float(values.std(ddof=1)),
            "num_seeds": len(values)
        })

    save_csv("accuracy_summary.csv", summary_rows)
    save_csv("bootstrap_results.csv", bootstrap_rows)

    mlp, cnn, targets = records[42]
    mlp_matrix = confusion_matrix(targets, mlp)
    cnn_matrix = confusion_matrix(targets, cnn)

    plot_confusion(mlp_matrix, "mlp")
    plot_confusion(cnn_matrix, "cnn")
    plot_seed_results(accuracies)

    class_rows = []
    for label, name in enumerate(CLASSES):
        mask = targets == label
        mlp_accuracy = float(np.mean(mlp[mask] == targets[mask]))
        cnn_accuracy = float(np.mean(cnn[mask] == targets[mask]))

        class_rows.append({
            "class": name,
            "count": int(mask.sum()),
            "mlp_accuracy": mlp_accuracy,
            "cnn_accuracy": cnn_accuracy,
            "cnn_minus_mlp": cnn_accuracy - mlp_accuracy
        })

    save_csv("per_class_accuracy.csv", class_rows)
    plot_per_class(class_rows)

    disagreement_rows = []
    for index in range(len(targets)):
        mlp_correct = bool(mlp[index] == targets[index])
        cnn_correct = bool(cnn[index] == targets[index])

        if mlp_correct != cnn_correct:
            winner = "cnn" if cnn_correct else "mlp"
            disagreement_rows.append({
                "test_index": index,
                "true_class": CLASSES[targets[index]],
                "mlp_prediction": CLASSES[mlp[index]],
                "cnn_prediction": CLASSES[cnn[index]],
                "correct_model": winner
            })

    save_csv("disagreements.csv", disagreement_rows)

    cnn_only = sum(
        row["correct_model"] == "cnn" for row in disagreement_rows
    )
    mlp_only = len(disagreement_rows) - cnn_only

    print("\nFINAL ACCURACY SUMMARY")
    for row in summary_rows:
        print(
            f"{row['model'].upper()}: "
            f"{row['mean_accuracy'] * 100:.2f}% "
            f"+/- {row['std_accuracy'] * 100:.2f} pp"
        )

    print("\nPAIRED BOOTSTRAP 95% CONFIDENCE INTERVALS")
    for row in bootstrap_rows:
        print(
            f"Seed {row['seed']}: "
            f"Difference={row['cnn_minus_mlp'] * 100:.2f} pp, "
            f"95% CI=[{row['ci_lower'] * 100:.2f}, "
            f"{row['ci_upper'] * 100:.2f}] pp"
        )

    print("\nSEED 42 ERROR ANALYSIS")
    print(f"CNN correct, MLP wrong: {cnn_only}")
    print(f"MLP correct, CNN wrong: {mlp_only}")
    print(f"Total disagreements: {len(disagreement_rows)}")
    print(f"\nResults saved to {ROOT}")

if __name__ == "__main__":
    main()
