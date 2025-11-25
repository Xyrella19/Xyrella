import os
from typing import Tuple
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# ------------------------
# Path resolving (robust)
# ------------------------
def _resolve_cifar10_root(root: str) -> str:
    """
    Return a directory that directly contains 'cifar-10-batches-py'.
    Tries:
      1) root
      2) root/cifar10, root/CIFAR10
      3) parent(root)
      4) parent(root)/cifar10, parent(root)/CIFAR10
    If none matches, return the original root (then _ensure will raise).
    """
    root = os.path.abspath(root)
    parent = os.path.dirname(root)

    candidates = [
        root,
        os.path.join(root, "cifar10"),
        os.path.join(root, "CIFAR10"),
        parent,
        os.path.join(parent, "cifar10"),
        os.path.join(parent, "CIFAR10"),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "cifar-10-batches-py")):
            return c
    return root


def _ensure_cifar10_exists(root: str):
    if not os.path.isdir(os.path.join(root, "cifar-10-batches-py")):
        msg = [
            "CIFAR-10 not found.",
            f"Looked for: {os.path.abspath(root)}/cifar-10-batches-py",
            "Fix one of the following:",
            "  • Put the extracted folder 'cifar-10-batches-py' under the path above, OR",
            "  • Set TrainConfig.data_dir to a directory that contains 'cifar-10-batches-py'.",
            "Tip: If your data_dir is './data/cifar10' but the extracted folder is in './data/',",
            "     this loader will now auto-resolve to './data/'.",
        ]
        raise FileNotFoundError("\n".join(msg))


# ------------------------
# Datasets
# ------------------------
class CIFAR10Pair(Dataset):
    """
    CIFAR-10 dataset that returns two augmented views (x1, x2) without labels.
    """
    def __init__(self, root: str, train: bool, transform):
        resolved = _resolve_cifar10_root(root)
        _ensure_cifar10_exists(resolved)
        self.base = datasets.CIFAR10(root=resolved, train=train, download=False)
        self.data = self.base.data           # numpy array [N, 32, 32, 3]
        self.targets = self.base.targets     # not used
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.fromarray(self.data[index])
        x1 = self.transform(img)
        x2 = self.transform(img)
        return x1, x2


# ------------------------
# Transforms
# ------------------------
def _ssl_transform_cifar10():
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    return transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _eval_transform_cifar10():
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# ------------------------
# Public entry
# ------------------------
def make_loaders(data_dir: str, batch_size: int, num_workers: int):
    """
    Returns:
        dl_pretrain: (x1, x2) for SSL/clustering training
        dl_train_eval: (x, y) on train split for kNN/eval
        dl_test: (x, y) on test split
    """
    resolved = _resolve_cifar10_root(data_dir)
    print(f"[dataset root] resolved to: {os.path.abspath(resolved)}")
    _ensure_cifar10_exists(resolved)

    # Datasets
    ds_ssl = CIFAR10Pair(root=resolved, train=True, transform=_ssl_transform_cifar10())
    ds_train_eval = datasets.CIFAR10(root=resolved, train=True,
                                     transform=_eval_transform_cifar10(), download=False)
    ds_test = datasets.CIFAR10(root=resolved, train=False,
                               transform=_eval_transform_cifar10(), download=False)

    # Loaders
    dl_pretrain = DataLoader(
        ds_ssl, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    dl_train_eval = DataLoader(
        ds_train_eval, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    dl_test = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    return dl_pretrain, dl_train_eval, dl_test
