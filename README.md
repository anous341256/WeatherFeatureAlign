# WeatherFeatureAlign

Local research repository for paired degraded-to-clean feature prediction and
weather-robust object detection on KITTI. The repository is intentionally local
and has no Git remote configured.

## What the experiment tests

The same KITTI frame is rendered into clean, fog, rain, and synthetic low-light
versions. A trainable ResNet18 student processes a degraded image and predicts
the frozen clean-teacher feature through a two-layer MLP. The learned encoder is
then compared with an ImageNet encoder in Faster R-CNN.

This is feature alignment on synthetically paired images. It is **not** real
day/night scene registration and it does not establish robustness to real
night-driving data.

## Repository layout

- `src/`: data generation, feature pretraining, detector training, and evaluation
- `tools/`: reproducible launch and comparison utilities
- `configs/`: dataset and local experiment configuration
- `docs/`: experiment status and provenance
- `results/`: generated evaluation reports and comparison tables

Large datasets and checkpoints remain in their existing locations under
`D:/New_research/datasets` and `D:/New_research/runs`.

## Current five-class evaluation

The comparison uses the same five-class KITTI split, frozen ResNet18 encoder,
Faster R-CNN architecture, seed, and weather evaluation code. The only intended
difference is ImageNet versus degraded-to-clean predictive initialization.

The completed summary is in
`results/five_class_weather_eval/comparison.md`, with machine-readable overall
and per-class CSV/JSON tables beside it.

Run from PowerShell:

```powershell
conda activate yolo_env
powershell -ExecutionPolicy Bypass -File tools/run_five_class_eval.ps1
```

The launcher resumes at the model level: an existing valid summary JSON skips
that model. It writes one report per model and then creates CSV, JSON, and
Markdown comparison tables.

## Environment snapshot

The completed local run uses Python 3.10, PyTorch 2.7.1+cu118, torchvision
0.22.1+cu118, torchmetrics 1.9.0, and an RTX 3070 Laptop GPU.

## Video inference

Single-model inference accepts an ordinary MP4 and writes frame-level JSON plus
an annotated MP4:

```powershell
python src/infer_video.py `
  --input path/to/input.mp4 `
  --checkpoint path/to/model_best.pth `
  --output-dir results/video_inference
```

Matched baseline-versus-predictive comparison:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run_video_pk.ps1
```

The side-by-side video is qualitative because the downloaded night-driving
clip has no ground-truth boxes. Accuracy claims remain tied to the labeled KITTI
weather evaluation.

## Controlled synthetic-lowlight video PK

Run the complete paired-video pipeline locally:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run_synthetic_lowlight_video_pk.ps1
```

It creates a temporally stable `lowlight_medium` video using the exact training
augmentation ranges, evaluates both detectors on the daylight and degraded
versions, renders the model comparison, and reports clean-to-lowlight detection
retention. Retention is a consistency measure; labeled KITTI-derived mAP remains
the accuracy measure.

For a lighter, readable display profile:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run_synthetic_lowlight_video_pk.ps1 `
  -Profile demo_mild `
  -OutputDir results/synthetic_video_pk/pexels_5921059_mild
```

`demo_mild` is deliberately outside the original training augmentation range
and must not be reported as a matched-distribution benchmark.

## In-sample application demo

To generate a short, explicitly overfit demo from training-split images, with
ground truth above and both model outputs below:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run_insample_demo.ps1
```

This artifact demonstrates that the video application and visualization work.
It is labeled `IN-SAMPLE DEMO` throughout and is not evidence of test-set or
real-night generalization.

## Complete visual PK package

Render the aligned daylight/lowlight comparison from cached predictions:

```powershell
powershell -ExecutionPolicy Bypass -File tools/render_complete_visual_pk.ps1
```

The package contains a 2x2 full-length video, separate baseline and predictive
day-versus-lowlight videos, six full-resolution comparison screenshots, and a
contact sheet. Every panel uses the same frames and confidence threshold.
