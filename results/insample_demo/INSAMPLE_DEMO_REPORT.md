# In-sample synthetic-lowlight demo

**This video uses images from the detector training split. It is an overfit/in-sample application demo, not test accuracy or generalization evidence.**

Images were selected using ground-truth object count, size, and class diversity; model outputs were not used for selection.

| Model | GT boxes | Predictions | IoU50 matches | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| ImageNet baseline | 760 | 523 | 449 | 0.859 | 0.591 |
| Predictive aligned | 760 | 615 | 535 | 0.870 | 0.704 |
