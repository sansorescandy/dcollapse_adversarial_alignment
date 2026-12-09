"""
Neural architectures for Source-Only, DANN, and base CDAN (Section 4.2).

Shared Backbone & Bottleneck:
    - ImageNet-1K pre-trained ResNet-50 encoder (2048-d)
    - Bottleneck block: Linear(2048 -> 256) + BatchNorm1d(256) + ReLU
    - Task classifier: Linear(256 -> K), K in {31, 65}

Adversarial Modules:
    - Gradient Reversal Layer (GRL) [Ganin et al., JMLR 2016]
    - DANN: Multi-layer domain discriminator on 256-d bottleneck features
    - CDAN: Base Conditional Domain Adversarial Network [Long et al., NeurIPS 2018]
      using randomized multilinear conditioning (dim=1024) WITHOUT entropy-weighting
      (CDAN+E) so that geometric compression is strictly attributable to alignment.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class GradientReversalFunction(torch.autograd.Function):
    """Autograd function implementing identity forward pass and negated scaled backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Wraps GradientReversalFunction with configurable reversal coefficient alpha."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, alpha: float = None) -> torch.Tensor:
        coeff = self.alpha if alpha is None else alpha
        return GradientReversalFunction.apply(x, coeff)


class ResNet50Bottleneck(nn.Module):
    """ResNet-50 feature extractor projecting into the audited d = 256 bottleneck."""

    def __init__(self, bottleneck_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        base_resnet = models.resnet50(weights=weights)

        self.conv_layers = nn.Sequential(
            base_resnet.conv1,
            base_resnet.bn1,
            base_resnet.relu,
            base_resnet.maxpool,
            base_resnet.layer1,
            base_resnet.layer2,
            base_resnet.layer3,
            base_resnet.layer4,
            base_resnet.avgpool,
        )
        in_features = base_resnet.fc.in_features  # 2048

        self.bottleneck = nn.Sequential(
            nn.Linear(in_features, bottleneck_dim),
            nn.BatchNorm1d(bottleneck_dim),
            nn.ReLU(inplace=True),
        )
        self.bottleneck_dim = bottleneck_dim

        # Xavier initialization for bottleneck projection
        nn.init.xavier_normal_(self.bottleneck[0].weight)
        nn.init.zeros_(self.bottleneck[0].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_layers(x)
        h = torch.flatten(h, 1)
        z = self.bottleneck(h)
        return z


class DomainDiscriminator(nn.Module):
    """Multi-layer domain discriminator (input_dim -> 1024 -> 1024 -> 1)."""

    def __init__(self, input_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RandomizedMultilinearMap(nn.Module):
    """
    Randomized multilinear map approximating f (x) g in R^output_dim (Long et al., 2018).
    Used when feature_dim * num_classes > 4096 (here 256 * 31 = 7936 > 4096).
    """

    def __init__(self, feature_dim: int, num_classes: int, output_dim: int = 1024) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.register_buffer("rf_feature", torch.randn(feature_dim, output_dim))
        self.register_buffer("rf_softmax", torch.randn(num_classes, output_dim))

    def forward(self, features: torch.Tensor, softmax_probs: torch.Tensor) -> torch.Tensor:
        proj_f = torch.mm(features, self.rf_feature)
        proj_g = torch.mm(softmax_probs, self.rf_softmax)
        return (proj_f * proj_g) / math.sqrt(self.output_dim)


class DANNModel(nn.Module):
    """
    Domain-Adversarial Neural Network (and Source-Only baseline when domain loss is omitted).
    """

    def __init__(self, num_classes: int = 31, bottleneck_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = ResNet50Bottleneck(bottleneck_dim=bottleneck_dim, pretrained=pretrained)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)
        self.grl = GradientReversalLayer()
        self.discriminator = DomainDiscriminator(input_dim=bottleneck_dim)

        nn.init.xavier_normal_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self, x: torch.Tensor, alpha: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.backbone(x)
        logits = self.classifier(z)
        rev_z = self.grl(z, alpha=alpha)
        domain_logits = self.discriminator(rev_z)
        return logits, domain_logits, z


class CDANModel(nn.Module):
    """
    Base Conditional Domain Adversarial Network (CDAN without entropy conditioning).
    """

    def __init__(
        self,
        num_classes: int = 31,
        bottleneck_dim: int = 256,
        random_dim: int = 1024,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = ResNet50Bottleneck(bottleneck_dim=bottleneck_dim, pretrained=pretrained)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)
        self.grl = GradientReversalLayer()
        self.multilinear_map = RandomizedMultilinearMap(
            feature_dim=bottleneck_dim,
            num_classes=num_classes,
            output_dim=random_dim,
        )
        self.discriminator = DomainDiscriminator(input_dim=random_dim)

        nn.init.xavier_normal_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self, x: torch.Tensor, alpha: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.backbone(x)
        logits = self.classifier(z)
        probs = F.softmax(logits, dim=-1)
        joint_rep = self.multilinear_map(z, probs)
        rev_joint = self.grl(joint_rep, alpha=alpha)
        domain_logits = self.discriminator(rev_joint)
        return logits, domain_logits, z
