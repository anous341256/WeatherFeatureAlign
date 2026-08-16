# Night-driving video comparison

The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.

## Unlabeled video statistics

| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 338 | 14 | 0.041 | 0.520 | 55.77 |
| Predictive aligned | 338 | 63 | 0.186 | 0.577 | 58.10 |

At class-matched IoU >= 0.50, the models share 4 detections; baseline-only=10, predictive-only=59, agreement Jaccard=0.055.

These counts are not accuracy: the downloaded video has no ground-truth boxes.

## Labeled synthetic-lowlight benchmark

| ImageNet mAP | Predictive mAP | Delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

This labeled result uses synthetic low light aligned to KITTI frames and should not be presented as real-night accuracy.
