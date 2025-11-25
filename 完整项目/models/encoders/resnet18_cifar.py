# CIFAR-style ResNet-18 encoder (3x3 stem, no maxpool). Outputs 512-d raw features.
from typing import Optional
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

ENCODER_OUT_DIM = 512

def _as_backbone(m: nn.Module) -> nn.Module:
    return nn.Sequential(
        m.conv1, m.bn1, m.relu,
        m.maxpool,
        m.layer1, m.layer2, m.layer3, m.layer4,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),  # [N, 512]
    )

def build_encoder(
    cifar_small_input: bool = True,
    pretrained: bool = False,
    weights: Optional[ResNet18_Weights] = ResNet18_Weights.IMAGENET1K_V1,
) -> nn.Module:
    m = resnet18(weights=(weights if pretrained else None))
    if cifar_small_input:
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    backbone = _as_backbone(m)
    backbone.out_dim = ENCODER_OUT_DIM
    return backbone
