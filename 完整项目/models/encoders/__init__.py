# Encoder plug-in loader.
# Add a new file under models/encoders/ and export:
#   ENCODER_OUT_DIM: int
#   build_encoder(**kwargs) -> nn.Module  (must set .out_dim or define ENCODER_OUT_DIM)
#
# Then select it by name, e.g. "resnet18_cifar" or "resnet50_cifar", without touching any other file.

from importlib import import_module
from typing import Any

_PKG = __name__  # "models.encoders"

def _qualify(name: str) -> str:
    if "." in name:
        return name
    return f"{_PKG}.{name}"

def build(name: str, **kwargs) -> Any:
    mod = import_module(_qualify(name))
    fn = getattr(mod, "build_encoder", None)
    if fn is None:
        raise ImportError(f"{mod.__name__} must define build_encoder(**kwargs)")
    enc = fn(**kwargs)
    out_dim = getattr(mod, "ENCODER_OUT_DIM", None) or getattr(enc, "out_dim", None)
    if out_dim is None:
        raise ValueError(f"{mod.__name__} must expose ENCODER_OUT_DIM or encoder.out_dim")
    if not hasattr(enc, "out_dim"):
        setattr(enc, "out_dim", int(out_dim))
    return enc

def get_out_dim(name: str) -> int:
    mod = import_module(_qualify(name))
    out_dim = getattr(mod, "ENCODER_OUT_DIM", None)
    if out_dim is None:
        enc = build(name)  # will also set .out_dim
        out_dim = getattr(enc, "out_dim", None)
    if out_dim is None:
        raise ValueError(f"Cannot resolve output dim for {name}")
    return int(out_dim)
