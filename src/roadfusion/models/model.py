import torch
import torch.nn as nn
from .backbone import ResNetBackbone, FPN
from .heads.detection import DummyDetHead
from .heads.segmentation import SimpleSegHead


class RoadFusionModel(nn.Module):
    def __init__(self, backbone="resnet18", fpn_channels=128, heads_cfg=None):
        super().__init__()
        self.backbone = ResNetBackbone(backbone, pretrained=True)
        self.fpn = FPN(self.backbone.out_channels, out_channels=fpn_channels)
        heads_cfg = heads_cfg or {}
        self.det_head = DummyDetHead(in_channels=fpn_channels, num_classes=heads_cfg.get("detection", {}).get("num_classes", 5))
        self.drivable_head = SimpleSegHead(in_channels=fpn_channels, num_classes=heads_cfg.get("drivable", {}).get("num_classes", 2))
        self.pothole_head = SimpleSegHead(in_channels=fpn_channels, num_classes=heads_cfg.get("pothole", {}).get("num_classes", 2))
        self.lane_head = SimpleSegHead(in_channels=fpn_channels, num_classes=heads_cfg.get("lane", {}).get("num_classes", 2))

    def forward(self, x):
        feats = self.fpn(self.backbone(x))
        det = self.det_head(feats)
        B, C, H, W = x.shape
        img_size = (H, W)
        drivable = self.drivable_head(feats, img_size)
        pothole = self.pothole_head(feats, img_size)
        lane = self.lane_head(feats, img_size)
        return {
            "detection": det,
            "drivable": drivable,
            "pothole": pothole,
            "lane": lane,
        }
