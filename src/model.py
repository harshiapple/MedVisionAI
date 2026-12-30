
import torch.nn as nn
from torchvision import models


def build_model(num_classes=2, freeze_backbone=True):

    # Load a model pretrained on ImageNet
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze pretrained feature extraction layers
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the original 1000-class output layer
    input_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, num_classes)
    )

    return model
