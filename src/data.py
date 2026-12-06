import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

def get_loaders(batch_size=128, split_seed=42, train_seed=42):
    transform = transforms.ToTensor()

    full_train = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )

    test_data = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )

    indices = list(range(len(full_train)))
    labels = full_train.targets.numpy()

    train_idx, val_idx = train_test_split(
        indices,
        test_size=6000,
        random_state=split_seed,
        stratify=labels
    )

    generator = torch.Generator().manual_seed(train_seed)

    train_loader = DataLoader(
        Subset(full_train, train_idx),
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        Subset(full_train, val_idx),
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
