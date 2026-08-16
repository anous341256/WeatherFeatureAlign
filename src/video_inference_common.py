from __future__ import annotations

import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

from eval_fasterrcnn_kitti5_weather import CLASS_NAMES, load_model


CLASS_COLORS = {
    1: (80, 220, 80),
    2: (80, 180, 255),
    3: (255, 180, 60),
    4: (220, 100, 220),
    5: (80, 80, 255),
}


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div_(255.0)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def filtered_detections(output: dict[str, torch.Tensor], threshold: float) -> list[dict]:
    scores = output["scores"].detach().cpu().numpy()
    boxes = output["boxes"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    detections = []
    for box, score, label in zip(boxes, scores, labels):
        if float(score) < threshold:
            continue
        label_id = int(label)
        detections.append(
            {
                "bbox_xyxy": [round(float(value), 2) for value in box],
                "score": round(float(score), 6),
                "label": label_id,
                "class_name": CLASS_NAMES.get(label_id, f"class_{label_id}"),
            }
        )
    return detections


def inference_statistics(records: list[dict], inference_seconds: float) -> dict:
    detections = [det for record in records for det in record["detections"]]
    class_counts = Counter(det["class_name"] for det in detections)
    scores = [det["score"] for det in detections]
    frame_count = len(records)
    return {
        "processed_frames": frame_count,
        "total_detections": len(detections),
        "detections_per_frame": len(detections) / frame_count if frame_count else 0.0,
        "mean_confidence": float(np.mean(scores)) if scores else 0.0,
        "median_confidence": float(np.median(scores)) if scores else 0.0,
        "class_counts": dict(sorted(class_counts.items())),
        "model_inference_seconds": inference_seconds,
        "model_fps": frame_count / inference_seconds if inference_seconds else 0.0,
    }


def infer_video(
    input_video: Path,
    checkpoint: Path,
    model_name: str,
    output_json: Path,
    threshold: float = 0.35,
    batch_size: int = 2,
    frame_stride: int = 1,
    max_frames: int | None = None,
    device_name: str = "cuda",
) -> dict:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if batch_size <= 0 or frame_stride <= 0:
        raise ValueError("batch_size and frame_stride must be positive")
    if not input_video.exists() or not checkpoint.exists():
        raise FileNotFoundError(f"Missing input or checkpoint: {input_video}, {checkpoint}")

    device = resolve_device(device_name)
    print(f"Loading {model_name}: {checkpoint}")
    model = load_model(checkpoint, device)
    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    records: list[dict] = []
    batch_frames: list[np.ndarray] = []
    batch_indices: list[int] = []
    inference_seconds = 0.0
    selected_count = 0

    def flush_batch() -> None:
        nonlocal inference_seconds
        if not batch_frames:
            return
        tensors = [frame_to_tensor(frame).to(device) for frame in batch_frames]
        synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(tensors)
        synchronize(device)
        inference_seconds += time.perf_counter() - start
        for frame_index, output in zip(batch_indices, outputs):
            records.append(
                {
                    "frame_index": frame_index,
                    "timestamp_sec": frame_index / source_fps if source_fps else 0.0,
                    "detections": filtered_detections(output, threshold),
                }
            )
        batch_frames.clear()
        batch_indices.clear()

    frame_index = 0
    wall_start = time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % frame_stride == 0:
            batch_frames.append(frame)
            batch_indices.append(frame_index)
            selected_count += 1
            if len(batch_frames) >= batch_size:
                flush_batch()
                if len(records) % 100 == 0:
                    print(f"{model_name}: {len(records)} frames")
            if max_frames is not None and selected_count >= max_frames:
                break
        frame_index += 1
    flush_batch()
    capture.release()
    wall_seconds = time.perf_counter() - wall_start

    stats = inference_statistics(records, inference_seconds)
    stats["wall_seconds"] = wall_seconds
    payload = {
        "model_name": model_name,
        "checkpoint": str(checkpoint.resolve()),
        "input_video": str(input_video.resolve()),
        "threshold": threshold,
        "batch_size": batch_size,
        "frame_stride": frame_stride,
        "video": {
            "width": width,
            "height": height,
            "fps": source_fps,
            "source_frame_count": source_frames,
        },
        "stats": stats,
        "frames": records,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved predictions: {output_json}")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def draw_detections(frame: np.ndarray, detections: Iterable[dict], title: str) -> np.ndarray:
    canvas = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in det["bbox_xyxy"])
        label = int(det["label"])
        color = CLASS_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = f"{det['class_name']} {det['score']:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        text_top = max(0, y1 - text_height - 8)
        cv2.rectangle(canvas, (x1, text_top), (x1 + text_width + 6, y1), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 3, max(text_height + 1, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        title,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer


def render_single_video(input_video: Path, payload: dict, output_video: Path) -> None:
    records = {record["frame_index"]: record for record in payload["frames"]}
    stride = int(payload["frame_stride"])
    capture = cv2.VideoCapture(str(input_video))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) / stride
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(output_video, fps, (width, height))
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        record = records.get(frame_index)
        if record is not None:
            title = f"{payload['model_name']} | threshold={payload['threshold']:.2f}"
            writer.write(draw_detections(frame, record["detections"], title))
        frame_index += 1
    capture.release()
    writer.release()


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def agreement_statistics(baseline: dict, predictive: dict, iou_threshold: float = 0.5) -> dict:
    baseline_frames = {record["frame_index"]: record for record in baseline["frames"]}
    predictive_frames = {record["frame_index"]: record for record in predictive["frames"]}
    matched = 0
    baseline_total = 0
    predictive_total = 0
    class_matches: Counter = Counter()
    for frame_index in sorted(baseline_frames.keys() & predictive_frames.keys()):
        base_dets = baseline_frames[frame_index]["detections"]
        pred_dets = predictive_frames[frame_index]["detections"]
        baseline_total += len(base_dets)
        predictive_total += len(pred_dets)
        candidates = []
        for base_index, base_det in enumerate(base_dets):
            for pred_index, pred_det in enumerate(pred_dets):
                if base_det["label"] != pred_det["label"]:
                    continue
                iou = box_iou(base_det["bbox_xyxy"], pred_det["bbox_xyxy"])
                if iou >= iou_threshold:
                    candidates.append((iou, base_index, pred_index, base_det["class_name"]))
        used_base, used_pred = set(), set()
        for _, base_index, pred_index, class_name in sorted(candidates, reverse=True):
            if base_index in used_base or pred_index in used_pred:
                continue
            used_base.add(base_index)
            used_pred.add(pred_index)
            matched += 1
            class_matches[class_name] += 1
    union_count = baseline_total + predictive_total - matched
    return {
        "iou_threshold": iou_threshold,
        "matched_detections": matched,
        "baseline_detections": baseline_total,
        "predictive_detections": predictive_total,
        "baseline_only": baseline_total - matched,
        "predictive_only": predictive_total - matched,
        "agreement_jaccard": matched / union_count if union_count else 1.0,
        "matched_by_class": dict(sorted(class_matches.items())),
    }


def render_comparison_video(
    input_video: Path,
    baseline: dict,
    predictive: dict,
    output_video: Path,
    panel_width: int = 960,
) -> None:
    base_records = {record["frame_index"]: record for record in baseline["frames"]}
    pred_records = {record["frame_index"]: record for record in predictive["frames"]}
    common_indices = base_records.keys() & pred_records.keys()
    stride = int(baseline["frame_stride"])
    capture = cv2.VideoCapture(str(input_video))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    panel_height = int(round(source_height * panel_width / source_width))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) / stride
    writer = open_writer(output_video, fps, (panel_width * 2, panel_height))
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in common_indices:
            left = draw_detections(
                frame, base_records[frame_index]["detections"], "Baseline: ImageNet frozen"
            )
            right = draw_detections(
                frame,
                pred_records[frame_index]["detections"],
                "Predictive: degraded-to-clean frozen",
            )
            left = cv2.resize(left, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
            writer.write(np.concatenate((left, right), axis=1))
        frame_index += 1
    capture.release()
    writer.release()

