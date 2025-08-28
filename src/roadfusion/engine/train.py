import argparse
import os
import random
import yaml
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from roadfusion.models import RoadFusionModel
from roadfusion.losses.criterion import UncertaintyMTLoss
from roadfusion.data.dummy import DummyMultiTaskDataset, collate_fn


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_dataloaders(cfg):
    if cfg["train"]["dataset"] == "dummy":
        train_ds = DummyMultiTaskDataset(length=cfg["train"]["images_per_epoch"], image_size=(256, 512))
    else:
        raise NotImplementedError("Only dummy dataset is wired. Add adapters in roadfusion.data.*")
    if cfg["val"]["dataset"] == "dummy":
        val_ds = DummyMultiTaskDataset(length=cfg["val"]["images"], image_size=(256, 512))
    else:
        raise NotImplementedError

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg["val"]["batch_size"], shuffle=False, num_workers=cfg["val"]["num_workers"], collate_fn=collate_fn)
    return train_loader, val_loader


def build_model(cfg):
    model = RoadFusionModel(backbone=cfg["model"]["backbone"], fpn_channels=cfg["model"]["fpn_channels"], heads_cfg=cfg["model"]["heads"])
    return model


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, step0, log_interval, writer):
    model.train()
    pbar = tqdm(loader, desc="train", leave=False)
    step = step0
    for images, targets in pbar:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(images)
            loss_dict = criterion(outputs, targets)
            loss = loss_dict["total"]
        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg_optim.get("grad_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_optim["grad_clip"]) 
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg_optim.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_optim["grad_clip"]) 
            optimizer.step()
        if step % log_interval == 0:
            writer.add_scalar("train/total", loss.item(), step)
            for k, v in loss_dict.items():
                if k != "total":
                    writer.add_scalar(f"train/{k}", float(v.item() if hasattr(v, 'item') else v), step)
        step += 1
    return step


def evaluate(model, loader, criterion, device, step, writer):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)["total"].item()
            tot += loss
    avg = tot / max(1, len(loader))
    writer.add_scalar("val/total", avg, step)
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    out_dir = cfg.get("output_dir", "outputs/run")
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = get_dataloaders(cfg)
    model = build_model(cfg).to(device)

    criterion = UncertaintyMTLoss(init_log_vars=cfg["loss"]["init_log_vars"]) if cfg["loss"].get("use_uncertainty", True) else None
    assert criterion is not None

    global cfg_optim
    cfg_optim = cfg["optim"]
    if cfg_optim["name"].lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg_optim["lr"], weight_decay=cfg_optim.get("weight_decay", 0.0))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg_optim["lr"], momentum=0.9, weight_decay=cfg_optim.get("weight_decay", 0.0))

    use_amp = bool(cfg_optim.get("amp", True) and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    epochs = cfg_optim.get("epochs", 1)
    step = 0
    best = 1e9
    for epoch in range(1, epochs + 1):
        step = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, step, cfg.get("log_interval", 50), writer)
        if epoch % cfg.get("val_interval", 1) == 0:
            val_loss = evaluate(model, val_loader, criterion, device, step, writer)
            if val_loss < best:
                best = val_loss
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                }, os.path.join(out_dir, "best.pt"))
        if epoch % cfg.get("save_interval", 1) == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }, os.path.join(out_dir, f"epoch_{epoch}.pt"))

    writer.close()


if __name__ == "__main__":
    main()
