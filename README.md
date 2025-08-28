# RoadFusion

A modular, multi-task PyTorch project for road scene understanding:
- Object detection
- Drivable-area segmentation
- Pothole segmentation
- Lane detection

This repo ships a runnable skeleton with a dummy dataset so you can verify the training loop, logging, and checkpoints end-to-end. Replace the dataset and heads progressively.

## Quickstart

1) Create and activate a Python 3.9+ env.
2) Install package in editable mode:
```
pip install -e .
```
3) Run a smoke test (tiny run on dummy data):
```
python -m roadfusion.engine.train --config configs/dummy.yaml
```
Outputs (checkpoints, logs) will be written to `outputs/`.

## Layout
- `src/roadfusion/` core library code
- `configs/` YAML configs
- `scripts/` helper scripts
- `data/` place datasets or symlinks (ignored by VCS)
- `outputs/` checkpoints and logs

## Next Steps
- Plug real datasets (BDD100K, Cityscapes, etc.) via dataset adapters.
- Swap dummy heads with FCOS and DeepLab-like decoders.
- Enable multi-task uncertainty weighting.
- Add evaluation scripts for COCO mAP, mIoU, Dice, and lane metrics.
