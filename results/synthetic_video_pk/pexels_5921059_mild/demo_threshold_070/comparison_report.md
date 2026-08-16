# Night-driving video comparison

The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.

## Unlabeled video statistics

| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 338 | 425 | 1.257 | 0.870 | 56.46 |
| Predictive aligned | 338 | 581 | 1.719 | 0.878 | 59.32 |

At class-matched IoU >= 0.50, the models share 214 detections; baseline-only=211, predictive-only=367, agreement Jaccard=0.270.

These counts are not accuracy: the downloaded video has no ground-truth boxes.

## Labeled synthetic-lowlight benchmark

| ImageNet mAP | Predictive mAP | Delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

This labeled result uses synthetic low light aligned to KITTI frames and should not be presented as real-night accuracy.
