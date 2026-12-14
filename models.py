"""ResNet-18 with the CIFAR stem (3x3 conv, stride 1, no max-pool)."""
import torch
import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18(num_classes=10):
    model = resnet18()
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def features_and_logits(model, x):
    """Penultimate features and logits in one forward pass."""
    z = model.relu(model.bn1(model.conv1(x)))
    z = model.layer4(model.layer3(model.layer2(model.layer1(model.maxpool(z)))))
    feats = torch.flatten(model.avgpool(z), 1)
    return feats, model.fc(feats)
