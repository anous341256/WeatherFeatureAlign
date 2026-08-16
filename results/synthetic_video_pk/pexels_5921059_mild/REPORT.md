# Controlled synthetic-lowlight video PK

The source and degraded videos have identical geometry. The degradation uses the `demo_mild` display profile rather than the training `lowlight_medium` range. It is intentionally milder and is evaluated as a readable demo, not as a matched-distribution accuracy benchmark.

## Video inference statistics

| Model | Domain | Frames | Detections | Det/frame | Mean confidence | Model FPS |
|---|---|---:|---:|---:|---:|---:|
| ImageNet baseline | daylight | 338 | 1653 | 4.891 | 0.638 | 56.13 |
| ImageNet baseline | synthetic_lowlight | 338 | 1351 | 3.997 | 0.611 | 56.48 |
| Predictive aligned | daylight | 338 | 1771 | 5.240 | 0.636 | 59.52 |
| Predictive aligned | synthetic_lowlight | 338 | 1721 | 5.092 | 0.618 | 59.26 |

## Clean-to-lowlight consistency (not accuracy)

A detection is retained when a same-class lowlight box matches its daylight counterpart at IoU >= 0.5. Daylight detections are a pseudo-reference, not ground truth.

| Model | Matched | Daylight count | Lowlight count | Retention vs daylight | Lowlight supported by daylight | Set Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet baseline | 681 | 1653 | 1351 | 0.412 | 0.504 | 0.293 |
| Predictive aligned | 1024 | 1771 | 1721 | 0.578 | 0.595 | 0.415 |

## Labeled lowlight accuracy (decision evidence)

| Baseline mAP | Predictive mAP | Absolute delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

The labeled result above belongs to the original training-matched `lowlight_medium` condition. It is contextual evidence, not the accuracy of this unannotated video. Video retention measures prediction stability rather than correctness.

## Interpretation

The predictive model retains 1024 daylight detections under low light versus 681 for the baseline. Of the lowlight boxes, 59.5% from the predictive model and 50.4% from the baseline match a same-model daylight box.

For this mild display profile, the predictive model preserves 57.8% of its daylight detections versus 41.2% for the baseline. This is suitable for demonstrating the application pipeline, but the clip has no ground truth.
