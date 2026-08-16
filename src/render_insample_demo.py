from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from video_inference_common import agreement_statistics, draw_detections, open_writer


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def precision_recall(gt: dict, prediction: dict) -> dict:
    match = agreement_statistics(gt, prediction)
    return {
        **match,
        "recall_iou50": match["matched_detections"] / match["baseline_detections"]
        if match["baseline_detections"]
        else 1.0,
        "precision_iou50": match["matched_detections"] / match["predictive_detections"]
        if match["predictive_detections"]
        else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render GT/baseline/predictive in-sample demo")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load(args.metadata)
    baseline = load(args.baseline)
    predictive = load(args.predictive)
    gt = metadata["ground_truth"]
    gt_frames = {item["frame_index"]: item for item in gt["frames"]}
    baseline_frames = {item["frame_index"]: item for item in baseline["frames"]}
    predictive_frames = {item["frame_index"]: item for item in predictive["frames"]}

    capture = cv2.VideoCapture(str(args.video))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    writer = open_writer(args.output_dir / "insample_gt_vs_models.mp4", fps, (width, height * 2))
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index not in gt_frames:
            frame_index += 1
            continue
        top = draw_detections(
            frame, gt_frames[frame_index]["detections"], "GROUND TRUTH | TRAIN SPLIT"
        )
        left = draw_detections(
            frame,
            baseline_frames[frame_index]["detections"],
            "Baseline | threshold 0.70",
        )
        right = draw_detections(
            frame,
            predictive_frames[frame_index]["detections"],
            "Predictive aligned | threshold 0.70",
        )
        left = cv2.resize(left, (width // 2, height), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (width - width // 2, height), interpolation=cv2.INTER_AREA)
        writer.write(np.concatenate((top, np.concatenate((left, right), axis=1)), axis=0))
        frame_index += 1
    capture.release()
    writer.release()

    baseline_metrics = precision_recall(gt, baseline)
    predictive_metrics = precision_recall(gt, predictive)
    summary = {
        "warning": metadata["purpose"],
        "threshold": baseline["threshold"],
        "baseline": baseline_metrics,
        "predictive": predictive_metrics,
    }
    (args.output_dir / "insample_demo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report = [
        "# In-sample synthetic-lowlight demo",
        "",
        "**This video uses images from the detector training split. It is an overfit/in-sample application demo, not test accuracy or generalization evidence.**",
        "",
        "Images were selected using ground-truth object count, size, and class diversity; model outputs were not used for selection.",
        "",
        "| Model | GT boxes | Predictions | IoU50 matches | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
        f"| ImageNet baseline | {baseline_metrics['baseline_detections']} | {baseline_metrics['predictive_detections']} | {baseline_metrics['matched_detections']} | {baseline_metrics['precision_iou50']:.3f} | {baseline_metrics['recall_iou50']:.3f} |",
        f"| Predictive aligned | {predictive_metrics['baseline_detections']} | {predictive_metrics['predictive_detections']} | {predictive_metrics['matched_detections']} | {predictive_metrics['precision_iou50']:.3f} | {predictive_metrics['recall_iou50']:.3f} |",
    ]
    (args.output_dir / "INSAMPLE_DEMO_REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "INSAMPLE_DEMO_REPORT.md")


if __name__ == "__main__":
    main()
