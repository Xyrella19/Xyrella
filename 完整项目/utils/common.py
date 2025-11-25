import os
import random
from typing import Optional, Dict, Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Make results as reproducible as reasonably possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For strict determinism (may slow down a bit):
    torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
    torch.backends.cudnn.benchmark = False     # type: ignore[attr-defined]


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_ckpt(state: Dict[str, Any], path: str) -> None:
    """
    Save a checkpoint dict. Commonly {'model': model.state_dict(), ...}
    """
    _ensure_parent_dir(path)
    torch.save(state, path)


def load_ckpt(model: torch.nn.Module, path: str, strict: bool = True) -> Dict[str, Any]:
    """
    Load a checkpoint into `model`. Accepts either:
      - a dict with key 'model' (preferred), or
      - a raw state_dict.
    Returns the whole checkpoint dict (so you can read extra keys if any).
    """
    ckpt = torch.load(path, map_location="cpu")
    state_dict = ckpt.get("model", ckpt)  # support both formats
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if (missing or unexpected) and strict:
        # Keep the same behavior as torch: raise only if strict and mismatch.
        raise RuntimeError(f"State dict mismatch. missing={missing}, unexpected={unexpected}")
    return ckpt


def maybe_load_ckpt(model: torch.nn.Module, path: Optional[str], strict: bool = True) -> Optional[Dict[str, Any]]:
    """
    Load a checkpoint into `model` if `path` exists; otherwise do nothing.
    Returns the checkpoint dict if loaded, else None.
    """
    if path is None:
        return None
    try:
        if os.path.isfile(path):
            return load_ckpt(model, path, strict=strict)
        return None
    except Exception:
        # 交由上层决定如何处理（上层已有 try/except 或提示）
        raise
