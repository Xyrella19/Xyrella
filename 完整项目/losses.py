from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# DEC KL Loss (来自 OCR page 14)
class DecKLLoss(nn.Module):
    """
    DEC KL(P||Q), where Q = softmax(logits / t), and
    P_ik = q_ik^2 / sum_i q_ik, normalized over k for each i.
    """
    def __init__(self, temperature: float = 0.4, eps: float = 1e-8):
        super().__init__()
        self.t = float(temperature)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        q = F.softmax(logits / max(1e-6, self.t), dim=1) # [N, K]
        fk = q.sum(dim=0, keepdim=True).clamp_min(self.eps) # [1, K]
        # 修正：将 keepkeepdim=True 改为 keepdim=True
        p = (q * q) / fk
        p = (p / p.sum(dim=1, keepdim=True).clamp_min(self.eps)).detach() # <--- 修正这里
        loss = F.kl_div((q + self.eps).log(), p, reduction="batchmean")
        return loss

# Cross-View Assignment (symmetric CE) (来自 OCR page 15)
class CrossViewAssignment(nn.Module):
    """
    Symmetric cross-entropy consistency between two views' prototype logits.
    """
    def __init__(self, temperature: float = 0.4):
        super().__init__()
        self.t = float(temperature)

    def forward(self, logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
        s1 = logits1 / max(1e-6, self.t)
        s2 = logits2 / max(1e-6, self.t)
        p1 = F.softmax(s1, dim=1)
        p2 = F.softmax(s2, dim=1)
        # symmetric CE; stop-grad on targets
        loss12 = -(p1.detach() * F.log_softmax(s2, dim=1)).sum(dim=1).mean()
        loss21 = -(p2.detach() * F.log_softmax(s1, dim=1)).sum(dim=1).mean()
        return 0.5 * (loss12 + loss21)

# SimCLR NT-Xent (新增)
class NTXentLoss(nn.Module):
    """
    SimCLR NT-Xent using only two augmented views as positives.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.t = float(temperature)

    @staticmethod
    def _pairwise_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        return a @ b.t() # [N, N]

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # Concatenate both views
        Z = torch.cat([z1, z2], dim=0) # [2N, d]

        # Compute cosine similarity matrix
        sim = NTXentLoss._pairwise_cosine(Z, Z) / max(1e-6, self.t)

        N2 = sim.size(0) # 2N
        N = z1.size(0)   # N

        # Mask self-similarities (diagonal elements)
        mask = torch.eye(N2, dtype=torch.bool, device=sim.device)
        sim.masked_fill_(mask, float("-inf"))

        # Positives: (i, i+N) and (i+N, i)
        # For a batch of N samples, the positives are (0,N), (1,N+1)...(N-1, 2N-1)
        # and (N,0), (N+1,1)...(2N-1, N-1)
        labels = torch.arange(N, device=z1.device)
        # Create labels for both directions
        labels = torch.cat([labels + N, labels], dim=0) # [N, N+1, ..., 2N-1, 0, 1, ..., N-1]

        # Compute cross-entropy loss
        loss = F.cross_entropy(sim, labels)
        return loss