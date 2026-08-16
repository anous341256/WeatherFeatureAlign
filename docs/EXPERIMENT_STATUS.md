# Experiment status

## Completed before repository consolidation

- Paired synthetic fog/rain/low-light generation for 5,984 KITTI training frames.
- ResNet18 degraded-to-clean feature prediction for 20 epochs, seed 42.
- Feature-similarity evaluation on 1,497 paired validation frames per condition.
- Three-class Faster R-CNN downstream training and weather evaluation.
- Five-class frozen-encoder Faster R-CNN training for ImageNet and predictive
  initializations.

## Completed in this repository

- Five-class evaluation on clean, fog-heavy, rain-heavy, low-light-medium,
  blur-medium, and snow-medium validation sets.
- Matched overall and per-class comparison tables for ImageNet and predictive
  frozen encoders.

The predictive encoder improves overall mAP in all six controlled conditions.
The largest relative changes are on synthetic low light (`+111.86%`) and heavy
rain (`+105.67%`). Clean mAP also rises from `0.5354` to `0.5615`.

## Scientific limitation

All adverse conditions are synthetic transformations of the corresponding clean
KITTI images. Results measure controlled degradation robustness, not transfer to
independently captured real nighttime scenes.
