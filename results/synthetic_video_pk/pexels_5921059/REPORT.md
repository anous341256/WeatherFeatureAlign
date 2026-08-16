# Controlled synthetic-lowlight video PK

The source and degraded videos have identical geometry. The degradation uses the project's exact `lowlight_medium` Albumentations recipe, with one seeded parameter sample replayed across every frame to prevent artificial flicker.

## Video inference statistics

| Model | Domain | Frames | Detections | Det/frame | Mean confidence | Model FPS |
|---|---|---:|---:|---:|---:|---:|
| ImageNet baseline | daylight | 338 | 1653 | 4.891 | 0.638 | 56.13 |
| ImageNet baseline | synthetic_lowlight | 338 | 14 | 0.041 | 0.520 | 55.77 |
| Predictive aligned | daylight | 338 | 1771 | 5.240 | 0.636 | 59.52 |
| Predictive aligned | synthetic_lowlight | 338 | 63 | 0.186 | 0.577 | 58.10 |

## Clean-to-lowlight consistency (not accuracy)

A detection is retained when a same-class lowlight box matches its daylight counterpart at IoU >= 0.5. Daylight detections are a pseudo-reference, not ground truth.

| Model | Matched | Daylight count | Lowlight count | Retention vs daylight | Lowlight supported by daylight | Set Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet baseline | 4 | 1653 | 14 | 0.002 | 0.286 | 0.002 |
| Predictive aligned | 34 | 1771 | 63 | 0.019 | 0.540 | 0.019 |

## Labeled lowlight accuracy (decision evidence)

| Baseline mAP | Predictive mAP | Absolute delta | Relative change |
|---:|---:|---:|---:|
| 0.0835 | 0.1769 | +0.0934 | +111.86% |

Only the labeled KITTI-derived validation set supports an accuracy claim. The synthetic video adds temporal and qualitative evidence, while the retention metric measures prediction stability rather than correctness.

## Interpretation

The predictive model retains 34 daylight detections under low light versus 4 for the baseline. Of the lowlight boxes, 54.0% from the predictive model and 28.6% from the baseline match a same-model daylight box.

Both models still collapse under this severe sampled transform: fewer than 2% of daylight detections are retained. The supported conclusion is therefore relative robustness within the synthetic domain, not satisfactory night-driving performance or real-night generalization.
