# Night-driving video comparison

The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.

## Unlabeled video statistics

| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 338 | 1653 | 4.891 | 0.638 | 56.13 |
| Predictive aligned | 338 | 1771 | 5.240 | 0.636 | 59.52 |

At class-matched IoU >= 0.50, the models share 715 detections; baseline-only=938, predictive-only=1056, agreement Jaccard=0.264.

These counts are not accuracy: the downloaded video has no ground-truth boxes.

## Labeled synthetic-lowlight benchmark

| ImageNet mAP | Predictive mAP | Delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

This labeled result uses synthetic low light aligned to KITTI frames and should not be presented as real-night accuracy.
