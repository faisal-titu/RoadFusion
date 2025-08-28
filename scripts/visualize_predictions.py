import argparse
import os
import torch
import cv2
import numpy as np
from roadfusion.models import RoadFusionModel
from roadfusion.data.dummy import DummyMultiTaskDataset

COLORS = {
    "drivable": (0, 255, 0),
    "pothole": (0, 0, 255),
    "lane": (255, 255, 0),
}


def overlay_mask(img, mask, color, alpha=0.4):
    h, w = mask.shape
    overlay = img.copy()
    overlay[mask > 0] = (overlay[mask > 0] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="outputs/viz")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RoadFusionModel().to(device)
    model.eval()

    ds = DummyMultiTaskDataset(length=8)
    for i in range(len(ds)):
        sample = ds[i]
        img = (sample["image"].numpy().transpose(1,2,0) * 255).astype(np.uint8)
        inp = sample["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(inp)
        # Take argmax for masks
        dmask = out["drivable"].argmax(1).squeeze().cpu().numpy().astype(np.uint8)
        pmask = out["pothole"].argmax(1).squeeze().cpu().numpy().astype(np.uint8)
        lmask = out["lane"].argmax(1).squeeze().cpu().numpy().astype(np.uint8)

        vis = img.copy()
        vis = overlay_mask(vis, dmask, COLORS["drivable"])    
        vis = overlay_mask(vis, pmask, COLORS["pothole"])    
        vis = overlay_mask(vis, lmask, COLORS["lane"])       

        cv2.imwrite(os.path.join(args.output, f"viz_{i}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
