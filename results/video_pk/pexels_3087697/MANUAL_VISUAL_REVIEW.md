# Manual visual review

Five approximately evenly spaced frames (`20`, `80`, `150`, `230`, and `290`)
were reviewed from the side-by-side output at a common confidence threshold of
`0.35`.

## Observations

- At frames 20, 80, 150, and 230, the ImageNet baseline detects one or more
  visually obvious cars that the predictive model does not display.
- At frame 150, the baseline also produces small distant `Pedestrian` boxes
  whose correctness is uncertain at this resolution.
- At frame 290, both models detect the nearest leading car. The predictive
  model assigns lower confidence.
- Double-decker buses occur in the video, but `Bus` is absent from the five
  training classes. Boxes on buses can therefore be missing or mapped to an
  available vehicle class.

## Interpretation boundary

This small manual sample suggests that the predictive encoder's strong result
on synthetic low light does not automatically transfer to this real UK night
video at the same score threshold. It is not an accuracy estimate: the video
has no ground-truth boxes, and the two models have visibly different score
calibration. A labeled real-night set or a documented threshold-calibration
protocol is required for a defensible real-night ranking.

