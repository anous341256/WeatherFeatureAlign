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

## Controlled synthetic-lowlight video

- A 338-frame daylight dash-cam video was transformed with the exact
  `lowlight_medium` training recipe. One seed-42 parameter sample was replayed
  across all frames to preserve temporal continuity.
- The sampled transform reduced mean luminance to 7.7% of the source video.
- At confidence 0.35, the predictive model produced 63 lowlight detections,
  of which 34 matched its daylight predictions at same-class IoU >= 0.5. The
  baseline produced 14, of which 4 matched its daylight predictions.
- Predictive clean-to-lowlight retention was 1.92%, versus 0.24% for the
  baseline. This is a relative robustness gain, but both absolute retention
  rates are poor under the sampled severity.
- The labeled synthetic-lowlight validation set remains the accuracy evidence:
  mAP 0.1769 predictive versus 0.0835 baseline. Video retention is diagnostic,
  not an accuracy metric.

## Readable and in-sample demos

- A separate `demo_mild` profile reduces mean luminance to 49.2% of the
  daylight source. It is intentionally outside the original lowlight training
  range and is a visualization setting, not another benchmark condition.
- On the external Pexels clip at confidence 0.35, predictive clean-to-mild
  retention was 57.8%, versus 41.2% for the baseline. The clip remains
  unannotated and exposes some KITTI-to-consumer-video false detections.
- A second artifact uses 12 training-split KITTI images selected by label count,
  size, and class diversity without looking at model outputs. Each image is
  held for eight frames to exercise the MP4 inference and rendering path.
- At confidence 0.70, the in-sample predictive model achieved IoU50 precision
  87.0% and recall 70.4%; the baseline achieved 85.9% and 59.1%. These numbers
  are explicitly overfit/in-sample demo diagnostics, not evaluation results.

## Complete comparison visualization

- A 338-frame, 1920x1080 four-panel video aligns daylight baseline, daylight
  predictive, synthetic-mild baseline, and synthetic-mild predictive outputs.
- Two additional 1920x540 videos show each model's daylight and lowlight output
  side by side for the complete clip.
- Six aligned four-panel screenshots and one contact sheet provide static
  evidence for reports and slides.
- At the shared 0.70 display threshold, the daylight detection counts are 623
  baseline and 665 predictive; the synthetic-mild counts are 425 and 581.
  Because the external clip is unlabeled, these counts remain qualitative.
