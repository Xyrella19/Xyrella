# models/heads.py
import importlib
import torch
import torch.nn as nn

class HeadConfig:
    def __init__(self, encoder_name: str):
        self.encoder_name = encoder_name

class SSLModel(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.encoder = self._build_encoder(cfg.encoder_name)
        self.out_dim = int(getattr(self.encoder, "out_dim", None) or getattr(self.encoder, "ENCODER_OUT_DIM"))
        assert self.out_dim > 0, "encoder must set .out_dim or ENCODER_OUT_DIM"
        self.prototypes: nn.Linear | None = None

    # ----- encoder loader -----
    def _build_encoder(self, name: str) -> nn.Module:
        mod = importlib.import_module(f"models.encoders.{name}")
        if not hasattr(mod, "build_encoder"):
            raise ImportError(f"models.encoders.{name} must define build_encoder(**kwargs)")
        return mod.build_encoder()

    # ----- features (raw GAP features) -----
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    # used by pretrain/cluster: NO projector, raw features only
    def forward_project(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)

    # ----- prototypes -----
    def set_num_prototypes(self, k: int):
        """Create prototypes and move them to the same device as the encoder."""
        self.prototypes = nn.Linear(self.out_dim, int(k), bias=False)
        enc_device = next(self.encoder.parameters()).device
        self.prototypes.to(enc_device)

    def forward_prototypes(self, z: torch.Tensor, temperature: float) -> torch.Tensor:
        assert self.prototypes is not None, "call set_num_prototypes(k) first"
        # device guard (safety)
        if self.prototypes.weight.device != z.device:
            self.prototypes.to(z.device)
        w = self.prototypes.weight  # [K, D]
        return (z @ w.t()) / max(1e-6, float(temperature))
