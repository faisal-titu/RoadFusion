import torch
from torch.utils.data import Dataset
import numpy as np


class DummyMultiTaskDataset(Dataset):
    """Generates synthetic images and labels for smoke tests.
    - Images: random noise 3x256x512
    - Detection: no boxes (skip loss) for simplicity
    - Segmentation: simple blobs for each task
    """
    def __init__(self, length=128, image_size=(256, 512)):
        self.length = length
        self.H, self.W = image_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img = torch.rand(3, self.H, self.W)
        # Create simple circular blobs for masks
        yy, xx = torch.meshgrid(torch.arange(self.H), torch.arange(self.W), indexing="ij")
        center_x = (idx * 37) % self.W
        center_y = (idx * 19) % self.H
        dist2 = (xx - center_x) ** 2 + (yy - center_y) ** 2
        drivable = (dist2 < (min(self.H, self.W) // 3) ** 2).long()  # binary
        pothole = ((dist2 > (min(self.H, self.W) // 5) ** 2) & (dist2 < (min(self.H, self.W) // 4) ** 2)).long()
        lane = ((yy % 40) < 3).long()  # thin horizontal stripes

        target = {
            "image": img,
            "detection": None,  # no boxes in dummy; test missing-label path
            "drivable": drivable,
            "pothole": pothole,
            "lane": lane,
        }
        return target


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    # Keep other targets as list to allow missing labels or different shapes
    det = [b["detection"] for b in batch]
    drivable = torch.stack([b["drivable"] for b in batch], dim=0)
    pothole = torch.stack([b["pothole"] for b in batch], dim=0)
    lane = torch.stack([b["lane"] for b in batch], dim=0)
    return images, {"detection": det, "drivable": drivable, "pothole": pothole, "lane": lane}
