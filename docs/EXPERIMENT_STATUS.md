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

## Video application

- Arbitrary MP4 input, batched GPU inference, confidence filtering, and
  frame-level JSON export are implemented.
- Single-model annotated MP4 and baseline-versus-predictive side-by-side MP4
  rendering are implemented.
- A 299-frame, 1280x720 real night-driving clip was processed successfully;
  the generated side-by-side video contains 299 frames at 1920x540.
- Model-only throughput on the RTX 3070 Laptop GPU was 53.8 FPS for the
  ImageNet baseline and 57.9 FPS for the predictive model in one run. Because
  the architectures are identical, this small difference should be treated as
  run-to-run noise rather than a speed advantage.
