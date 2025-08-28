import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits, targets, eps: float = 1e-6):
    # logits: (B, C, H, W); targets: (B, H, W) with 0..C-1
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    targets_onehot = F.one_hot(targets.clamp_min(0), num_classes).permute(0,3,1,2).float()
    dims = (0,2,3)
    intersection = (probs * targets_onehot).sum(dims)
    union = probs.sum(dims) + targets_onehot.sum(dims)
    dice = (2 * intersection + eps) / (union + eps)
    loss = 1 - dice.mean()
    return loss


class UncertaintyMTLoss(nn.Module):
    def __init__(self, init_log_vars=None):
        super().__init__()
        self.tasks = ["detection", "drivable", "pothole", "lane"]
        init_log_vars = init_log_vars or {t: 0.0 for t in self.tasks}
        self.log_vars = nn.ParameterDict({t: nn.Parameter(torch.tensor(float(v))) for t, v in init_log_vars.items()})

    def forward(self, outputs, targets):
        losses = {}
        total = 0.0
        # Detection: skip if labels missing (dummy dataset)
        det_labels = targets["detection"]
        if any(lbl is not None for lbl in det_labels):
            det_loss = torch.tensor(0.0, device=outputs["drivable"].device)
            losses["detection"] = det_loss
            s = self.log_vars["detection"]
            total = total + 0.5 * torch.exp(-s) * det_loss + 0.5 * s
        # Drivable
        drv_logits = outputs["drivable"]
        drv_targets = targets["drivable"].to(drv_logits.device)
        ce_drv = F.cross_entropy(drv_logits, drv_targets)
        dice_drv = dice_loss(drv_logits, drv_targets)
        l_drv = ce_drv + 0.5 * dice_drv
        losses["drivable"] = l_drv.detach()
        s = self.log_vars["drivable"]
        total = total + 0.5 * torch.exp(-s) * l_drv + 0.5 * s
        # Pothole
        p_logits = outputs["pothole"]
        p_targets = targets["pothole"].to(p_logits.device)
        ce_p = F.cross_entropy(p_logits, p_targets)
        dice_p = dice_loss(p_logits, p_targets)
        l_p = ce_p + 0.5 * dice_p
        losses["pothole"] = l_p.detach()
        s = self.log_vars["pothole"]
        total = total + 0.5 * torch.exp(-s) * l_p + 0.5 * s
        # Lane
        l_logits = outputs["lane"]
        l_targets = targets["lane"].to(l_logits.device)
        ce_l = F.cross_entropy(l_logits, l_targets)
        dice_l = dice_loss(l_logits, l_targets)
        l_lane = ce_l + 0.5 * dice_l
        losses["lane"] = l_lane.detach()
        s = self.log_vars["lane"]
        total = total + 0.5 * torch.exp(-s) * l_lane + 0.5 * s
        losses["total"] = total
        return losses
