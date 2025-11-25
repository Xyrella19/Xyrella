"""
Dataset plug-in loader.

Add a new file under datasets/, exporting:

    def make_loaders(data_dir: str, batch_size: int, num_workers: int):
        return dl_pretrain, dl_train_eval, dl_test

Optional (for docs only):
    DEFAULT_NUM_CLASSES = <int>

Select at runtime with: --dataset <name>
Examples: --dataset cifar10, --dataset fashionmnist, or fully-qualified 'datasets.fashionmnist'.
"""
from importlib import import_module
from typing import Any

_PKG = __name__  # "datasets"

# Optional aliases for short names
ALIASES = {
    "cifar10": "datasets.cifar10",
    "fashionmnist": "datasets.fashionmnist",
    "fmnist": "datasets.fashionmnist",
}

def _qualify(name: str) -> str:
    if name in ALIASES:
        return ALIASES[name]
    if "." not in name:
        return f"{_PKG}.{name}"
    return name

def load(name: str) -> Any:
    mod = import_module(_qualify(name))
    if not hasattr(mod, "make_loaders"):
        raise ImportError(f"{mod.__name__} must define make_loaders(data_dir, batch_size, num_workers)")
    return mod
