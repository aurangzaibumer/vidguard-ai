# Model comparison (methodology)

Use this section in your report to compare:

- **YOLOv11 vs YOLOv8**: measured on the same validation split (mAP50-95, latency ms/frame on CPU/GPU).
- **R3D-18**: top-1/top-5 on your clip dataset; note Kinetics-pretrained vs fine-tuned checkpoints.

## How to fill the table

1. Export Ultralytics validation metrics from your eval runs.
2. Export torchvision evaluation for `r3d_18` after fine-tuning (or document zero-shot limitations).
3. Record hardware (CPU model / GPU model) and batch size.

## Example table (placeholder)

| Model | Split | Metric | Value | Device |
|------|-------|--------|-------|--------|
| yolo11n | val | mAP50 | TBD | CPU |
| yolov8n | val | mAP50 | TBD | CPU |
| r3d_18 | val clips | top-1 | TBD | CUDA |
