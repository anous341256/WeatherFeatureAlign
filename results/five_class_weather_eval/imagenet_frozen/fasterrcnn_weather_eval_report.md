# Faster R-CNN Weather Evaluation Report

Checkpoint: `D:\New_research\runs\downstream_detection_5cls\fasterrcnn_resnet18_imagenet_clean_frozen\best_checkpoint.pth`

Dataset: `D:\New_research\datasets\kitti_yolo_5cls`

| Condition | mAP | mAP50 | mAP75 | mAR100 | mAP Drop (%) | mAP50 Drop (%) |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.5354 | 0.8356 | 0.5870 | 0.6222 | 0.00 | 0.00 |
| fog_heavy | 0.3030 | 0.5483 | 0.2964 | 0.4045 | 43.40 | 34.39 |
| rain_heavy | 0.1788 | 0.3536 | 0.1626 | 0.2808 | 66.61 | 57.68 |
| lowlight_medium | 0.0835 | 0.1845 | 0.0640 | 0.1341 | 84.40 | 77.92 |
| blur_medium | 0.3166 | 0.6021 | 0.2943 | 0.4228 | 40.85 | 27.94 |
| snow_medium | 0.5128 | 0.8138 | 0.5583 | 0.6018 | 4.21 | 2.61 |
