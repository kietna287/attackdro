"""CIFAR-10 loaders with a seeded 80/20 train/validation split."""
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def cifar10_loaders(root, batch_size, val_ratio, seed):
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    train_full = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    val_full = torchvision.datasets.CIFAR10(root, train=True, download=False, transform=test_tf)
    test = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_tf)

    n_val = int(len(train_full) * val_ratio)
    split = random_split(train_full, [len(train_full) - n_val, n_val],
                         generator=torch.Generator().manual_seed(seed))
    train = Subset(train_full, split[0].indices)
    val = Subset(val_full, split[1].indices)

    return (DataLoader(train, batch_size, shuffle=True),
            DataLoader(val, batch_size, shuffle=False),
            DataLoader(test, batch_size, shuffle=False))
