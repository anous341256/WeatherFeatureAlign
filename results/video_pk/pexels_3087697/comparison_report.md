# Night-driving video comparison

The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.

## Unlabeled video statistics

| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 299 | 617 | 2.064 | 0.776 | 53.80 |
| Predictive aligned | 299 | 435 | 1.455 | 0.561 | 57.87 |

At class-matched IoU >= 0.50, the models share 165 detections; baseline-only=452, predictive-only=270, agreement Jaccard=0.186.

These counts are not accuracy: the downloaded video has no ground-truth boxes.

## Labeled synthetic-lowlight benchmark

| ImageNet mAP | Predictive mAP | Delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

This labeled result uses synthetic low light aligned to KITTI frames and should not be presented as real-night accuracy.
