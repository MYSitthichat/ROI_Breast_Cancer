"""CNN encoders that return feature vectors (no classifier head)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


FEATURE_DIMS = {
    "resnet50": 2048,
    "densenet121": 1024,
    "efficientnet_b0": 1280,
    "mobilenet_v2": 1280,
}


def build_encoder(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    weights_flag = True if pretrained else False
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if weights_flag else None
        m = models.resnet50(weights=weights)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
        return m, feat_dim
    if name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if weights_flag else None
        m = models.densenet121(weights=weights)
        feat_dim = m.classifier.in_features
        m.classifier = nn.Identity()
        return m, feat_dim
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if weights_flag else None
        m = models.efficientnet_b0(weights=weights)
        feat_dim = m.classifier[-1].in_features
        m.classifier = nn.Identity()
        return m, feat_dim
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if weights_flag else None
        m = models.mobilenet_v2(weights=weights)
        feat_dim = m.classifier[-1].in_features
        m.classifier = nn.Identity()
        return m, feat_dim
    raise ValueError(f"Unknown encoder: {name}")


class SingleBranchClassifier(nn.Module):
    """E1 / E2 / ROI baselines: encoder → linear logit."""

    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True) -> None:
        super().__init__()
        self.encoder, feat_dim = build_encoder(backbone, pretrained=pretrained)
        self.classifier = nn.Linear(feat_dim, 1)
        self.feat_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return self.classifier(feats).view(-1)


class ConcatFusionClassifier(nn.Module):
    """E3: Fg ⊕ Fl → dense → logit."""

    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True) -> None:
        super().__init__()
        self.global_encoder, gdim = build_encoder(backbone, pretrained=pretrained)
        self.local_encoder, ldim = build_encoder(backbone, pretrained=pretrained)
        self.feat_dim = gdim + ldim
        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x_full: torch.Tensor, x_roi: torch.Tensor) -> torch.Tensor:
        fg = self.global_encoder(x_full)
        fl = self.local_encoder(x_roi)
        if fg.ndim > 2:
            fg = torch.flatten(fg, 1)
        if fl.ndim > 2:
            fl = torch.flatten(fl, 1)
        fc = torch.cat([fg, fl], dim=1)
        return self.classifier(fc).view(-1)


class AttentionFusionClassifier(nn.Module):
    """
    E4 proposed attention fusion:
      Fc = [Fg; Fl]
      A  = sigmoid(W2(ReLU(W1(Fc))))
      Fr = A ⊙ Fc
      y  = Wo Fr + bo   (logits; sigmoid outside / BCEWithLogits)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        attn_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.global_encoder, gdim = build_encoder(backbone, pretrained=pretrained)
        self.local_encoder, ldim = build_encoder(backbone, pretrained=pretrained)
        self.feat_dim = gdim + ldim
        self.attn = nn.Sequential(
            nn.Linear(self.feat_dim, attn_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(attn_hidden, self.feat_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Linear(self.feat_dim, 1)

    def forward(self, x_full: torch.Tensor, x_roi: torch.Tensor) -> torch.Tensor:
        fg = self.global_encoder(x_full)
        fl = self.local_encoder(x_roi)
        if fg.ndim > 2:
            fg = torch.flatten(fg, 1)
        if fl.ndim > 2:
            fl = torch.flatten(fl, 1)
        fc = torch.cat([fg, fl], dim=1)
        a = self.attn(fc)
        fr = a * fc
        return self.classifier(fr).view(-1)
