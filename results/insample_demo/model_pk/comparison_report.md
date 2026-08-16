# Night-driving video comparison

The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.

## Unlabeled video statistics

| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 96 | 523 | 5.448 | 0.923 | 57.68 |
| Predictive aligned | 96 | 615 | 6.406 | 0.930 | 73.76 |

At class-matched IoU >= 0.50, the models share 444 detections; baseline-only=79, predictive-only=171, agreement Jaccard=0.640.

These counts are not accuracy: the downloaded video has no ground-truth boxes.
