from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_inference_common import (
    agreement_statistics,
    infer_video,
    render_comparison_video,
)


def load_labeled_lowlight(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    return next((row for row in rows if row["condition"] == "lowlight_medium"), None)


def write_report(path: Path, summary: dict) -> None:
    baseline = summary["models"]["baseline"]["stats"]
    predictive = summary["models"]["predictive"]["stats"]
    agreement = summary["unlabeled_video_agreement"]
    lines = [
        "# Night-driving video comparison",
        "",
        "The two frozen-encoder Faster R-CNN models process the exact same frames with the same confidence threshold.",
        "",
        "## Unlabeled video statistics",
        "",
        "| Model | Frames | Detections | Detections/frame | Mean confidence | Model FPS |",
        "|---|---:|---:|---:|---:|---:|",
        f"| ImageNet baseline | {baseline['processed_frames']} | {baseline['total_detections']} | {baseline['detections_per_frame']:.3f} | {baseline['mean_confidence']:.3f} | {baseline['model_fps']:.2f} |",
        f"| Predictive aligned | {predictive['processed_frames']} | {predictive['total_detections']} | {predictive['detections_per_frame']:.3f} | {predictive['mean_confidence']:.3f} | {predictive['model_fps']:.2f} |",
        "",
        f"At class-matched IoU >= {agreement['iou_threshold']:.2f}, the models share {agreement['matched_detections']} detections; baseline-only={agreement['baseline_only']}, predictive-only={agreement['predictive_only']}, agreement Jaccard={agreement['agreement_jaccard']:.3f}.",
        "",
        "These counts are not accuracy: the downloaded video has no ground-truth boxes.",
    ]
    labeled = summary.get("labeled_lowlight_benchmark")
    if labeled:
        lines.extend(
            [
                "",
                "## Labeled synthetic-lowlight benchmark",
                "",
                "| ImageNet mAP | Predictive mAP | Delta | Relative change |",
                "|---:|---:|---:|---:|",
                f"| {labeled['imagenet_map']:.4f} | {labeled['predictive_map']:.4f} | {labeled['map_delta']:+.4f} | {labeled['map_relative_change_percent']:+.2f}% |",
                "",
                "This labeled result uses synthetic low light aligned to KITTI frames and should not be presented as real-night accuracy.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two detectors on the same video")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--predictive-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--panel-width", type=int, default=960)
    parser.add_argument("--labeled-comparison", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = infer_video(
        args.input,
        args.baseline_checkpoint,
        "imagenet_frozen_baseline",
        args.output_dir / "baseline_predictions.json",
        args.threshold,
        args.batch,
        args.stride,
        args.max_frames,
        args.device,
    )
    predictive = infer_video(
        args.input,
        args.predictive_checkpoint,
        "degraded_to_clean_predictive_frozen",
        args.output_dir / "predictive_predictions.json",
        args.threshold,
        args.batch,
        args.stride,
        args.max_frames,
        args.device,
    )
    render_comparison_video(
        args.input,
        baseline,
        predictive,
        args.output_dir / "side_by_side.mp4",
        args.panel_width,
    )
    summary = {
        "input_video": str(args.input.resolve()),
        "confidence_threshold": args.threshold,
        "models": {
            "baseline": {"checkpoint": str(args.baseline_checkpoint.resolve()), "stats": baseline["stats"]},
            "predictive": {"checkpoint": str(args.predictive_checkpoint.resolve()), "stats": predictive["stats"]},
        },
        "unlabeled_video_agreement": agreement_statistics(baseline, predictive),
        "labeled_lowlight_benchmark": load_labeled_lowlight(args.labeled_comparison),
    }
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_report(args.output_dir / "comparison_report.md", summary)
    print(args.output_dir / "comparison_report.md")


if __name__ == "__main__":
    main()

