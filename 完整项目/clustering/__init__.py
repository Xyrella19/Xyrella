# clustering/__init__.py
from importlib import import_module

ALIASES = {
    "dec": "clustering.dec",
    "proto_cc": "clustering.proto_cc",
    "dec_core": "clustering.dec_core",
}

def _qualify(name: str) -> str:
    if name in ALIASES:
        return ALIASES[name]
    if "." not in name:
        return f"clustering.{name}"
    return name

def load(name: str):
    mod = import_module(_qualify(name))
    if not hasattr(mod, "train"):
        raise ImportError(f"{mod.__name__} must define train(model, dl_pretrain, cfg, device, out_dir, base_dir)")
    return mod
