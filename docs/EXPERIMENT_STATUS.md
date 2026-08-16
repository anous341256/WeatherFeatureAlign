# Experiment status

## Completed before repository consolidation

- Paired synthetic fog/rain/low-light generation for 5,984 KITTI training frames.
- ResNet18 degraded-to-clean feature prediction for 20 epochs, seed 42.
- Feature-similarity evaluation on 1,497 paired validation frames per condition.
- Three-class Faster R-CNN downstream training and weather evaluation.
- Five-class frozen-encoder Faster R-CNN training for ImageNet and predictive
  initializations.

## Running in this repository

- Five-class evaluation on clean, fog-heavy, rain-heavy, low-light-medium,
  blur-medium, and snow-medium validation sets.
- Matched comparison table for ImageNet and predictive encoders.

## Scientific limitation

All adverse conditions are synthetic transformations of the corresponding clean
KITTI images. Results measure controlled degradation robustness, not transfer to
independently captured real nighttime scenes.

