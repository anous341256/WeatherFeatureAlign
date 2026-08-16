# Five-class frozen-encoder weather comparison

Both models use the same detector, split, evaluation code, and frozen-encoder protocol.
Positive deltas favor the predictive degraded-to-clean encoder.

| Condition | ImageNet mAP | Predictive mAP | Delta | Relative change | ImageNet mAP50 | Predictive mAP50 | Delta | Relative change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 0.5354 | 0.5615 | +0.0261 | +4.88% | 0.8356 | 0.8492 | +0.0135 | +1.62% |
| fog_heavy | 0.3030 | 0.3899 | +0.0869 | +28.69% | 0.5483 | 0.6821 | +0.1339 | +24.42% |
| rain_heavy | 0.1788 | 0.3676 | +0.1889 | +105.67% | 0.3536 | 0.6437 | +0.2901 | +82.03% |
| lowlight_medium | 0.0835 | 0.1769 | +0.0934 | +111.86% | 0.1845 | 0.3653 | +0.1808 | +97.98% |
| blur_medium | 0.3166 | 0.3803 | +0.0637 | +20.11% | 0.6021 | 0.6880 | +0.0859 | +14.26% |
| snow_medium | 0.5128 | 0.5415 | +0.0287 | +5.59% | 0.8138 | 0.8346 | +0.0208 | +2.56% |

## Per-class mAP

| Condition | Class | ImageNet mAP | Predictive mAP | Delta | Relative change |
|---|---|---:|---:|---:|---:|
| clean | Car | 0.6662 | 0.6839 | +0.0177 | +2.66% |
| clean | Pedestrian | 0.3291 | 0.3490 | +0.0198 | +6.03% |
| clean | Cyclist | 0.4448 | 0.4747 | +0.0300 | +6.73% |
| clean | Van | 0.5996 | 0.6279 | +0.0283 | +4.72% |
| clean | Truck | 0.6371 | 0.6721 | +0.0349 | +5.48% |
| fog_heavy | Car | 0.4582 | 0.5508 | +0.0926 | +20.20% |
| fog_heavy | Pedestrian | 0.1810 | 0.2418 | +0.0608 | +33.60% |
| fog_heavy | Cyclist | 0.1404 | 0.2076 | +0.0672 | +47.87% |
| fog_heavy | Van | 0.3260 | 0.4418 | +0.1158 | +35.52% |
| fog_heavy | Truck | 0.4095 | 0.5077 | +0.0982 | +23.99% |
| rain_heavy | Car | 0.3422 | 0.5290 | +0.1868 | +54.59% |
| rain_heavy | Pedestrian | 0.1440 | 0.2350 | +0.0910 | +63.16% |
| rain_heavy | Cyclist | 0.1190 | 0.2126 | +0.0936 | +78.67% |
| rain_heavy | Van | 0.1532 | 0.4121 | +0.2589 | +169.05% |
| rain_heavy | Truck | 0.1354 | 0.4496 | +0.3142 | +231.96% |
| lowlight_medium | Car | 0.1591 | 0.2820 | +0.1228 | +77.21% |
| lowlight_medium | Pedestrian | 0.0913 | 0.1248 | +0.0334 | +36.62% |
| lowlight_medium | Cyclist | 0.0361 | 0.0953 | +0.0592 | +163.85% |
| lowlight_medium | Van | 0.0832 | 0.2242 | +0.1409 | +169.30% |
| lowlight_medium | Truck | 0.0477 | 0.1584 | +0.1107 | +231.86% |
| blur_medium | Car | 0.4688 | 0.5181 | +0.0493 | +10.52% |
| blur_medium | Pedestrian | 0.2055 | 0.2459 | +0.0404 | +19.66% |
| blur_medium | Cyclist | 0.1944 | 0.2605 | +0.0661 | +33.99% |
| blur_medium | Van | 0.3310 | 0.4104 | +0.0794 | +24.00% |
| blur_medium | Truck | 0.3836 | 0.4667 | +0.0831 | +21.66% |
| snow_medium | Car | 0.6523 | 0.6681 | +0.0159 | +2.43% |
| snow_medium | Pedestrian | 0.3197 | 0.3523 | +0.0326 | +10.18% |
| snow_medium | Cyclist | 0.4120 | 0.4338 | +0.0218 | +5.28% |
| snow_medium | Van | 0.5615 | 0.6026 | +0.0411 | +7.32% |
| snow_medium | Truck | 0.6187 | 0.6507 | +0.0320 | +5.18% |

## Scope note

The adverse domains are synthetic transformations aligned to the same KITTI frames; these results do not by themselves demonstrate real-night domain transfer.
