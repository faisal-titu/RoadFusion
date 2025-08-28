import torch
import torch.nn as nn


class DummyDetHead(nn.Module):
    """Toy anchor-free style head for smoke testing.
    Predicts class logits and box deltas per location on each FPN level.
    """
    def __init__(self, in_channels=128, num_classes=5):
        super().__init__()
        cls_layers = []
        reg_layers = []
        for _ in range(3):
            cls_layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
            reg_layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.cls_subnet = nn.Sequential(*cls_layers)
        self.reg_subnet = nn.Sequential(*reg_layers)
        self.cls_logits = nn.Conv2d(in_channels, num_classes, 3, padding=1)
        self.bbox_reg = nn.Conv2d(in_channels, 4, 3, padding=1)

    def forward(self, feats):
        outputs = []
        for f in feats:
            cls = self.cls_logits(self.cls_subnet(f))
            reg = self.bbox_reg(self.reg_subnet(f))
            outputs.append({"cls": cls, "reg": reg})
        return outputs
