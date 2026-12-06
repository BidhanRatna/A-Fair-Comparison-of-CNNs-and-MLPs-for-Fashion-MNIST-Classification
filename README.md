
# A Fair Comparison of CNNs and MLPs for Fashion-MNIST Classification

## CS 4715 — Deep Learning
University of Idaho, Fall 2026

### Research Question

How does a convolutional neural network (CNN) compare with a fully connected multilayer perceptron (MLP) on Fashion-MNIST classification when both models receive comparable training and hyperparameter-tuning budgets?

This project evaluates classification accuracy, training time, model size, and prediction errors under a shared experimental setup.

## Dataset

We use Fashion-MNIST from Zalando Research.

- 70,000 grayscale images, each 28 × 28 pixels
- 10 clothing categories
- 54,000 training images
- 6,000 validation images
- 10,000 official test images
- License: MIT

Source: https://github.com/zalandoresearch/fashion-mnist

The training/validation split is stratified with a fixed split seed of 42. The official test set remains separate.

The dataset is downloaded automatically using torchvision.

## Models

### MLP Baseline

The MLP flattens each image into 784 features and uses two fully connected hidden layers with ReLU activations.

Selected configuration:
- Hidden width: 256
- Learning rate: 0.001
- Parameters: 269,322

### CNN

The CNN uses two convolutional layers with ReLU activations and max pooling, followed by fully connected classification layers.

Selected configuration:
- Base convolutional width: 32
- Learning rate: 0.001
- Parameters: 421,642

## Experimental Design

Both models use:

- The same training and validation split
- Batch size: 128
- Cross-entropy loss
- Adam optimizer
- Maximum 15 training epochs
- Six hyperparameter configurations per model
- Three final random seeds: 42, 123, 2026

Hyperparameters are selected using validation accuracy only. For final runs, the checkpoint with the highest validation accuracy is used for test evaluation.

## Environment

The experiments were performed using:

- Python 3.13.7
- PyTorch 2.15.0
- Torchvision 0.29.2
- Apple Silicon Mac with MPS acceleration

Exact installed Python package versions are listed in `requirements.txt`.

## Installation

Clone the repository and enter its directory.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the Experiments

Run commands from the repository root.

### 1. Verify the dataset

```bash
python tests/check_dataset.py
```

### 2. Run model tests

```bash
python -m pytest tests/test_cnn.py tests/test_mlp.py -v
```

### 3. Run MLP hyperparameter tuning

```bash
python -m src.experiments --model mlp --epochs 15
```

### 4. Run CNN hyperparameter tuning

```bash
python -m src.experiments --model cnn --epochs 15
```

### 5. Run final evaluation

```bash
python -m src.final_evaluation
```

### 6. Generate statistical analysis and figures

```bash
python -m src.analyze_results
```

Results are saved under `results/`.

## Results

| Model | Mean Test Accuracy | Seed SD | Parameters |
|---|---|---|---|
| MLP | 88.84% | 0.47 pp | 269,322 |
| CNN | 91.90% | 0.23 pp | 421,642 |

Results are averages across three random seeds.

The CNN achieved an average improvement of approximately 3.06 percentage points.

Seed-specific paired bootstrap confidence intervals were also computed using 5,000 resamples per seed.

## Error Analysis

For seed 42:

- CNN correctly classified 608 images the MLP missed.
- MLP correctly classified 237 images the CNN missed.
- The largest per-class CNN improvement occurred for Coat classification.
- The MLP performed better for Dress classification.
- Shirt remained the lowest-accuracy category for the CNN.

Confusion matrices and per-class comparison figures are generated in `results/final/figures/`.

## Limitations

- Experiments use only Fashion-MNIST.
- The selected CNN has more parameters than the MLP.
- Only three random seeds were evaluated.
- Hyperparameter tuning used a limited search space.
- Results may vary across hardware and software environments.

## Reproducibility Notes

All experiment seeds are fixed in the code. The dataset is downloaded automatically. Model checkpoints and dataset files are not committed to GitHub.

Timing measurements are hardware-dependent. Fixed seeds do not guarantee identical results across all computing platforms.

## Project Contributors

- Ananda Lakshmi Shrestha — MLP baseline and data preparation
- Bidhan Ratna — CNN implementation and comparative evaluation

Contributions should be verified against the actual implementation and Git history.

## License and Data Attribution

Fashion-MNIST is provided by Zalando Research under the MIT License.

Repository: https://github.com/zalandoresearch/fashion-mnist
