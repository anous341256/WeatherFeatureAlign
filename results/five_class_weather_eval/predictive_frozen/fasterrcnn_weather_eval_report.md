# Faster R-CNN Weather Evaluation Report

Checkpoint: `D:\New_research\runs\downstream_detection_5cls\fasterrcnn_resnet18_predictive_clean_frozen\best_checkpoint.pth`

Dataset: `D:\New_research\datasets\kitti_yolo_5cls`

| Condition | mAP | mAP50 | mAP75 | mAR100 | mAP Drop (%) | mAP50 Drop (%) |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.5615 | 0.8492 | 0.6222 | 0.6390 | 0.00 | 0.00 |
| fog_heavy | 0.3899 | 0.6821 | 0.3943 | 0.4892 | 30.56 | 19.67 |
| rain_heavy | 0.3676 | 0.6437 | 0.3749 | 0.4804 | 34.53 | 24.19 |
| lowlight_medium | 0.1769 | 0.3653 | 0.1481 | 0.2748 | 68.49 | 56.98 |
| blur_medium | 0.3803 | 0.6880 | 0.3695 | 0.4785 | 32.27 | 18.98 |
| snow_medium | 0.5415 | 0.8346 | 0.5961 | 0.6277 | 3.56 | 1.71 |
