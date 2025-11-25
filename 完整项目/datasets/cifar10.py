# CIFAR-10 plugin: provides (x1,x2) two-view loader + eval loaders
import os
from typing import Tuple
from PIL import Image

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

DEFAULT_NUM_CLASSES = 10

def _resolve_cifar10_root(root: str) -> str:
    import os
    root = os.path.abspath(root)
    parent = os.path.dirname(root)
    cand = [
        root,
        os.path.join(root, "cifar10"),
        os.path.join(root, "CIFAR10"),
        parent,
        os.path.join(parent, "cifar10"),
        os.path.join(parent, "CIFAR10"),
    ]
    for c in cand:
        if os.path.isdir(os.path.join(c, "cifar-10-batches-py")):
            return c
    return root

def _ensure_cifar10_exists(root: str):
    import os
    if not os.path.isdir(os.path.join(root, "cifar-10-batches-py")):
        raise FileNotFoundError(
            "CIFAR-10 not found under: " + os.path.abspath(root) + "/cifar-10-batches-py"
        )

class CIFAR10Pair(Dataset):
    def __init__(self, root: str, train: bool, transform):
        resolved = _resolve_cifar10_root(root)
        _ensure_cifar10_exists(resolved)
        self.base = datasets.CIFAR10(root=resolved, train=train, download=False)
        self.data = self.base.data
        self.targets = self.base.targets
        self.transform = transform

    def __len__(self): return len(self.data)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.data[idx])
        x1 = self.transform(img)
        x2 = self.transform(img)
        return x1, x2

def _ssl_transform():
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    return transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

def _eval_transform():
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

def make_loaders(data_dir: str, batch_size: int, num_workers: int):
    resolved = _resolve_cifar10_root(data_dir)
    _ensure_cifar10_exists(resolved)

    ds_ssl = CIFAR10Pair(root=resolved, train=True, transform=_ssl_transform())
    ds_train_eval = datasets.CIFAR10(root=resolved, train=True, transform=_eval_transform(), download=False)
    ds_test = datasets.CIFAR10(root=resolved, train=False, transform=_eval_transform(), download=False)

    dl_pretrain = DataLoader(ds_ssl, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True, drop_last=True)
    dl_train_eval = DataLoader(ds_train_eval, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)
    return dl_pretrain, dl_train_eval, dl_test
