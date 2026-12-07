from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

train_data = FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
test_data = FashionMNIST(root="data", train=False, download=True, transform=ToTensor())

image, label = train_data[0]

print("Training samples:", len(train_data))
print("Test samples:", len(test_data))
print("Image shape:", tuple(image.shape))
print("First label:", label)
