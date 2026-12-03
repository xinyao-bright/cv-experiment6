"""Inception-v3 construction and the explicit input transform used in this lab."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import inception_v3


WEIGHT_URL = "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth"


def preprocess(images):
    """Resize N x 1 x 28 x 28 pixels and explicitly map [0,1] to [-1,1]."""
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
    return (images.expand(-1, 3, -1, -1) - 0.5) / 0.5


def create_model(pretrained, weight_path, initial_head=None, seed=42):
    """Load the complete official state first, then remove the unused aux head."""
    torch.manual_seed(seed)
    model = inception_v3(weights=None, aux_logits=pretrained, transform_input=False,
                         init_weights=False, dropout=0.5)
    if pretrained:
        weights = torch.load(Path(weight_path), map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
    model.aux_logits = False
    model.AuxLogits = None
    torch.manual_seed(seed + 1)
    model.fc = nn.Linear(2048, 10)
    if initial_head is not None:
        model.fc.load_state_dict(initial_head)
    return model


class LinearProbe(nn.Module):
    """A matched dropout-plus-linear head trained on standardized fixed features."""

    def __init__(self, initial_head):
        super().__init__()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(2048, 10)
        self.fc.load_state_dict(initial_head)

    def forward(self, features):
        return self.fc(self.dropout(features))
