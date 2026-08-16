from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from video_inference_common import draw_detections, open_writer


def load_payload(path: Path, threshold: float) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for record in payload["frames"]:
        record["detections"] = [
            detection
            for detection in record["detections"]
            if detection["score"] >= threshold
        ]
    payload["display_threshold"] = threshold
    return payload


def records_by_frame(payload: dict) -> dict[int, dict]:
    return {record["frame_index"]: record for record in payload["frames"]}


def resize_panel(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def draw_panel(
    frame: np.ndarray,
    record: dict,
    title: str,
    panel_width: int,
    panel_height: int,
) -> np.ndarray:
    return resize_panel(
        draw_detections(frame, record["detections"], title),
        panel_width,
        panel_height,
    )


def count_detections(payload: dict) -> int:
    return sum(len(record["detections"]) for record in payload["frames"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Render daylight/lowlight four-way PK")
    parser.add_argument("--day-video", type=Path, required=True)
    parser.add_argument("--lowlight-video", type=Path, required=True)
    parser.add_argument("--day-baseline", type=Path, required=True)
    parser.add_argument("--day-predictive", type=Path, required=True)
    parser.add_argument("--lowlight-baseline", type=Path, required=True)
    parser.add_argument("--lowlight-predictive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--panel-width", type=int, default=960)
    parser.add_argument("--panel-height", type=int, default=540)
    parser.add_argument("--screenshots", type=int, default=6)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    screenshot_dir = args.output_dir / "screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    day_baseline = load_payload(args.day_baseline, args.threshold)
    day_predictive = load_payload(args.day_predictive, args.threshold)
    low_baseline = load_payload(args.lowlight_baseline, args.threshold)
    low_predictive = load_payload(args.lowlight_predictive, args.threshold)
    day_baseline_frames = records_by_frame(day_baseline)
    day_predictive_frames = records_by_frame(day_predictive)
    low_baseline_frames = records_by_frame(low_baseline)
    low_predictive_frames = records_by_frame(low_predictive)
    common_frames = (
        day_baseline_frames.keys()
        & day_predictive_frames.keys()
        & low_baseline_frames.keys()
        & low_predictive_frames.keys()
    )

    day_capture = cv2.VideoCapture(str(args.day_video))
    low_capture = cv2.VideoCapture(str(args.lowlight_video))
    if not day_capture.isOpened() or not low_capture.isOpened():
        raise RuntimeError("Cannot open daylight or lowlight video")
    fps = float(day_capture.get(cv2.CAP_PROP_FPS))
    source_frames = min(
        int(day_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(low_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    screenshot_targets = {
        round((source_frames - 1) * index / max(1, args.screenshots - 1))
        for index in range(args.screenshots)
    }

    four_way_writer = open_writer(
        args.output_dir / "full_4way_pk.mp4",
        fps,
        (args.panel_width * 2, args.panel_height * 2),
    )
    baseline_writer = open_writer(
        args.output_dir / "baseline_day_vs_lowlight.mp4",
        fps,
        (args.panel_width * 2, args.panel_height),
    )
    predictive_writer = open_writer(
        args.output_dir / "predictive_day_vs_lowlight.mp4",
        fps,
        (args.panel_width * 2, args.panel_height),
    )

    screenshot_paths = []
    frame_index = 0
    rendered_frames = 0
    while True:
        day_ok, day_frame = day_capture.read()
        low_ok, low_frame = low_capture.read()
        if not day_ok or not low_ok:
            break
        if frame_index not in common_frames:
            frame_index += 1
            continue
        day_base_panel = draw_panel(
            day_frame,
            day_baseline_frames[frame_index],
            f"DAYLIGHT | Baseline | conf >= {args.threshold:.2f}",
            args.panel_width,
            args.panel_height,
        )
        day_pred_panel = draw_panel(
            day_frame,
            day_predictive_frames[frame_index],
            f"DAYLIGHT | Predictive aligned | conf >= {args.threshold:.2f}",
            args.panel_width,
            args.panel_height,
        )
        low_base_panel = draw_panel(
            low_frame,
            low_baseline_frames[frame_index],
            f"SYNTHETIC MILD | Baseline | conf >= {args.threshold:.2f}",
            args.panel_width,
            args.panel_height,
        )
        low_pred_panel = draw_panel(
            low_frame,
            low_predictive_frames[frame_index],
            f"SYNTHETIC MILD | Predictive aligned | conf >= {args.threshold:.2f}",
            args.panel_width,
            args.panel_height,
        )
        four_way = np.concatenate(
            (
                np.concatenate((day_base_panel, day_pred_panel), axis=1),
                np.concatenate((low_base_panel, low_pred_panel), axis=1),
            ),
            axis=0,
        )
        four_way_writer.write(four_way)
        baseline_writer.write(np.concatenate((day_base_panel, low_base_panel), axis=1))
        predictive_writer.write(np.concatenate((day_pred_panel, low_pred_panel), axis=1))
        if frame_index in screenshot_targets:
            screenshot_path = screenshot_dir / f"frame_{frame_index:04d}_4way.jpg"
            cv2.imwrite(str(screenshot_path), four_way)
            screenshot_paths.append(screenshot_path)
        rendered_frames += 1
        frame_index += 1

    day_capture.release()
    low_capture.release()
    four_way_writer.release()
    baseline_writer.release()
    predictive_writer.release()
    if not screenshot_paths:
        raise RuntimeError("No screenshots were rendered")

    thumbnails = [
        cv2.resize(cv2.imread(str(path)), (960, 540), interpolation=cv2.INTER_AREA)
        for path in screenshot_paths
    ]
    if len(thumbnails) % 2:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    contact_rows = [
        np.concatenate((thumbnails[index], thumbnails[index + 1]), axis=1)
        for index in range(0, len(thumbnails), 2)
    ]
    cv2.imwrite(
        str(args.output_dir / "screenshot_contact_sheet.jpg"),
        np.concatenate(contact_rows, axis=0),
    )

    summary = {
        "purpose": "Complete daylight-versus-synthetic-mild visual comparison",
        "threshold": args.threshold,
        "rendered_frames": rendered_frames,
        "fps": fps,
        "detections": {
            "daylight_baseline": count_detections(day_baseline),
            "daylight_predictive": count_detections(day_predictive),
            "lowlight_baseline": count_detections(low_baseline),
            "lowlight_predictive": count_detections(low_predictive),
        },
        "screenshots": [str(path.resolve()) for path in screenshot_paths],
        "videos": {
            "four_way": str((args.output_dir / "full_4way_pk.mp4").resolve()),
            "baseline_day_vs_lowlight": str(
                (args.output_dir / "baseline_day_vs_lowlight.mp4").resolve()
            ),
            "predictive_day_vs_lowlight": str(
                (args.output_dir / "predictive_day_vs_lowlight.mp4").resolve()
            ),
        },
        "limitation": "The external video is unlabeled; these are qualitative visualizations, not accuracy measurements.",
    }
    (args.output_dir / "visualization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# Daylight vs synthetic-lowlight visual PK",
        "",
        f"All panels use confidence threshold `{args.threshold:.2f}` and the same {rendered_frames} aligned frames.",
        "",
        "| Domain | Baseline detections | Predictive detections |",
        "|---|---:|---:|",
        f"| Daylight | {summary['detections']['daylight_baseline']} | {summary['detections']['daylight_predictive']} |",
        f"| Synthetic mild | {summary['detections']['lowlight_baseline']} | {summary['detections']['lowlight_predictive']} |",
        "",
        "The external clip has no ground-truth boxes. Detection counts and screenshots are qualitative application evidence, not accuracy.",
        "",
        "## Screenshot index",
        "",
    ]
    report_lines.extend(f"- `{path.name}`" for path in screenshot_paths)
    (args.output_dir / "VISUAL_PK_REPORT.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "VISUAL_PK_REPORT.md")


if __name__ == "__main__":
    main()
