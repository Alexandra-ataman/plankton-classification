"""Моя CNN и три варианта обучения ResNet18."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def block(n_in, n_out):
    return nn.Sequential(
        nn.Conv2d(n_in, n_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(n_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def small_cnn():
    return nn.Sequential(
        block(3, 16), block(16, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 3),
    )


def build_model(mode, pretrained=True):
    if mode == "cnn":
        return small_cnn()
    if mode not in ("head", "partial", "full"):
        raise ValueError(mode)

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.requires_grad_(mode == "full")
    if mode == "partial":
        model.layer4.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, 3)
    return model


def train_mode(model, mode):
    model.train()
    if mode != "cnn":
        # На маленьких батчах оставляю статистики ImageNet во всех трёх режимах.
        # В размороженных блоках коэффициенты BatchNorm получают градиент.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
