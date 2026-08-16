# WeatherFeatureAlign

> Predict degraded driving images toward clean visual features, then test whether
> the aligned representation improves weather-robust object detection.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![Classes](https://img.shields.io/badge/KITTI-5%20classes-2F80ED)
![Status](https://img.shields.io/badge/status-research%20prototype-F2C94C)

WeatherFeatureAlign compares two frozen ResNet18 encoders inside the same
Faster R-CNN detector:

- **ImageNet baseline** — standard ImageNet initialization;
- **Predictive aligned** — an encoder pretrained to predict the clean-image
  feature from a synthetically degraded version of the same KITTI frame.

The detector architecture, five classes, training split, optimization settings,
and evaluation code are held fixed. The intended experimental variable is the
encoder initialization.

## Visual demo

The video below aligns the same 338 frames in a 2 × 2 layout:

| | Baseline | Predictive aligned |
|---|---|---|
| **Top row** | Daylight | Daylight |
| **Bottom row** | Synthetic mild low light | Synthetic mild low light |

[![Open the complete four-panel video](results/visual_pk/pexels_5921059_mild/screenshots/frame_0000_4way.jpg)](results/visual_pk/pexels_5921059_mild/full_4way_pk.mp4)

**[▶ Open the complete 338-frame comparison video](results/visual_pk/pexels_5921059_mild/full_4way_pk.mp4)**

All panels use confidence threshold `0.70`. The external clip is unannotated,
so this video is qualitative application evidence rather than an accuracy test.

### Representative frames

| Early | Late | Final |
|---|---|---|
| ![Frame 0000](results/visual_pk/pexels_5921059_mild/screenshots/frame_0000_4way.jpg) | ![Frame 0270](results/visual_pk/pexels_5921059_mild/screenshots/frame_0270_4way.jpg) | ![Frame 0337](results/visual_pk/pexels_5921059_mild/screenshots/frame_0337_4way.jpg) |

At the shared display threshold, the daylight detection counts are `623`
baseline and `665` predictive; under the synthetic-mild transform they are
`425` and `581`. Counts are not precision or recall because this clip has no
ground-truth boxes.

## Method

```mermaid
flowchart LR
    A[Clean KITTI frame] --> T[Frozen clean teacher]
    B[Synthetic fog / rain / low light] --> S[Trainable ResNet18 student]
    T --> L[Feature prediction loss]
    S --> L
    S --> E[Predictive aligned encoder]
    E --> D[Frozen-encoder Faster R-CNN]
    I[ImageNet ResNet18] --> B0[Baseline Faster R-CNN]
    D --> C[Car / Pedestrian / Cyclist / Van / Truck]
    B0 --> C
```

The project evaluates two related questions:

1. Does degraded-to-clean feature prediction make paired features more similar?
2. Does that representation improve downstream detection when the encoder is
   frozen and the detector is trained under a matched protocol?

## Controlled five-class results

| Condition | Baseline mAP | Predictive mAP | Relative change |
|---|---:|---:|---:|
| Clean | 0.5354 | 0.5615 | +4.88% |
| Fog heavy | 0.3030 | 0.3899 | +28.69% |
| Rain heavy | 0.1788 | 0.3676 | +105.67% |
| Low light medium | 0.0835 | 0.1769 | +111.86% |
| Blur medium | 0.3166 | 0.3803 | +20.11% |
| Snow medium | 0.5128 | 0.5415 | +5.59% |

The large relative low-light gain starts from a weak baseline: absolute mAP is
still only `0.1769`. These results demonstrate controlled synthetic robustness,
not reliable real-night performance.

Full reports are available in
[`results/five_class_weather_eval`](results/five_class_weather_eval).

## Repository layout

```text
WeatherFeatureAlign/
├── configs/                 # Portable example and dataset configuration
├── data/SOURCES.json        # External-video provenance
├── docs/                    # Experiment status and limitations
├── results/                 # Compact reports plus the single showcase video
├── src/                     # Generation, training, evaluation, inference, rendering
├── tests/                   # Lightweight geometry/agreement tests
└── tools/                   # Reproducible PowerShell entry points
```

Datasets and checkpoints are intentionally excluded from Git.

## Setup

The reference run used Python 3.10, PyTorch 2.7.1, torchvision 0.22.1,
Albumentations 2.0.8, OpenCV 4.13, and an NVIDIA RTX 3070 Laptop GPU.

```powershell
conda create -n weather-align python=3.10 -y
conda activate weather-align
pip install -r requirements-eval.txt
```

Create a machine-local path configuration:

```powershell
Copy-Item configs/paths.example.json configs/paths.local.json
```

Edit `configs/paths.local.json` to point to the local KITTI five-class dataset
and the two checkpoints. This file is ignored by Git.

## Main commands

Evaluate the two checkpoints across six controlled conditions:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run_five_class_eval.ps1
```

Run one detector on an arbitrary MP4:

```powershell
python src/infer_video.py `
  --input path/to/input.mp4 `
  --checkpoint path/to/best_checkpoint.pth `
  --output-dir results/my_video
```

Rebuild the complete four-panel visualization after generating the prerequisite
videos and cached predictions:

```powershell
powershell -ExecutionPolicy Bypass -File tools/render_complete_visual_pk.ps1
```

## Scientific scope and limitations

- Weather transformations are synthetic and paired with their clean KITTI frame.
- `demo_mild` is deliberately easier than the training `lowlight_medium`
  distribution and exists for readable visualization.
- Detection counts on the showcase video are not accuracy measurements.
- In-sample artifacts remain labeled as in-sample and are not generalization
  evidence.
- The current result does not establish robustness to independently captured
  night-driving video.

See [`docs/EXPERIMENT_STATUS.md`](docs/EXPERIMENT_STATUS.md) for the complete
evidence boundary and experiment history.

## Data and provenance

The detection data follows the KITTI object-detection format. Download and use
KITTI under its own terms. The public demo source and license links are recorded
in [`data/SOURCES.json`](data/SOURCES.json). Model weights are not included.
