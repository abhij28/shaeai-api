# =============================================================================
#  model.py — EfficientNet-B0 skin condition classifier
# =============================================================================

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class SkinConditionModel(nn.Module):
    def __init__(self, out_classes: int):
        super().__init__()
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_features   = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, out_classes),
        )

    def forward(self, x):
        return self.backbone(x)
