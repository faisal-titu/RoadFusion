import torch
import torch.nn as nn
import torchvision.models as models


class ResNetBackbone(nn.Module):
    def __init__(self, name: str = "resnet18", pretrained: bool = True, out_indices=(1,2,3)):
        super().__init__()
        assert name in {"resnet18","resnet34","resnet50"}
        # Torchvision 0.15+ uses explicit Weights enums
        if pretrained:
            if name == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
            elif name == "resnet34":
                weights = models.ResNet34_Weights.DEFAULT
            else:
                weights = models.ResNet50_Weights.DEFAULT
        else:
            weights = None
        try:
            resnet = getattr(models, name)(weights=weights)
        except Exception:
            # Fallback if pretrained weights cannot be downloaded
            resnet = getattr(models, name)(weights=None)
        # stem
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        # stages
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.out_indices = out_indices
        self.out_channels = [128, 256, 512] if name in ("resnet18","resnet34") else [512, 1024, 2048]

    def forward(self, x):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        feats = [c3, c4, c5]
        return feats


class FPN(nn.Module):
    def __init__(self, in_channels, out_channels=128):
        super().__init__()
        assert len(in_channels) == 3
        C3, C4, C5 = in_channels
        self.lateral3 = nn.Conv2d(C3, out_channels, 1)
        self.lateral4 = nn.Conv2d(C4, out_channels, 1)
        self.lateral5 = nn.Conv2d(C5, out_channels, 1)
        self.out3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, feats):
        c3, c4, c5 = feats
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + nn.functional.interpolate(p5, scale_factor=2, mode="nearest")
        p3 = self.lateral3(c3) + nn.functional.interpolate(p4, scale_factor=2, mode="nearest")
        p3 = self.out3(p3)
        p4 = self.out4(p4)
        p5 = self.out5(p5)
        return [p3, p4, p5]
