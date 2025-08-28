import torch
import torch.nn as nn


class SimpleSegHead(nn.Module):
    """Lightweight segmentation head that upsamples P3 to image scale.
    For demo: share same head class for drivable/pothole/lane, different num_classes.
    """
    def __init__(self, in_channels=128, num_classes=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(in_channels, num_classes, 1)

    def forward(self, feats, img_size):
        p3 = feats[0]
        x = self.conv(p3)
        x = self.classifier(x)
        x = nn.functional.interpolate(x, size=img_size, mode="bilinear", align_corners=False)
        return x
