from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import albumentations as A
import cv2

from synthesize_lowlight_video import (
    add_panel_title,
    build_lowlight_transform,
    json_safe,
)
from video_inference_common import CLASS_NAMES, open_writer


def read_yolo_labels(path: Path) -> list[dict]:
    labels = []
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_zero, x, y, width, height = map(float, parts[:5])
        labels.append(
            {
                "label": int(class_zero) + 1,
                "class_name": CLASS_NAMES[int(class_zero) + 1],
                "normalized_xywh": [x, y, width, height],
            }
        )
    return labels


def candidate_score(labels: list[dict]) -> float:
    areas = [item["normalized_xywh"][2] * item["normalized_xywh"][3] for item in labels]
    visible = sum(area >= 0.002 for area in areas)
    diversity = len({item["label"] for item in labels})
    return visible + 0.75 * diversity + min(sum(areas), 0.25)


def choose_images(dataset: Path, count: int, seed: int) -> list[tuple[Path, list[dict]]]:
    image_dir = dataset / "images" / "train"
    label_dir = dataset / "labels" / "train"
    candidates = []
    for image_path in sorted(image_dir.glob("*.png")):
        labels = read_yolo_labels(label_dir / f"{image_path.stem}.txt")
        # Keep the demo readable: enough objects to be useful, but not a wall of boxes.
        if len(labels) < 2 or len(labels) > 8:
            continue
        if not any(
            item["normalized_xywh"][2] * item["normalized_xywh"][3] >= 0.003
            for item in labels
        ):
            continue
        candidates.append((candidate_score(labels), image_path, labels))
    random.Random(seed).shuffle(candidates)
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) < count:
        raise RuntimeError(f"Only {len(candidates)} suitable training images found")

    # Select from the high-quality pool without evaluating either model.
    pool = candidates[: max(count * 8, count)]
    step = len(pool) / count
    selected = [pool[min(int(index * step), len(pool) - 1)] for index in range(count)]
    return [(image_path, labels) for _, image_path, labels in selected]


def labels_to_detections(labels: list[dict], width: int, height: int) -> list[dict]:
    detections = []
    for item in labels:
        x, y, box_width, box_height = item["normalized_xywh"]
        detections.append(
            {
                "bbox_xyxy": [
                    (x - box_width / 2) * width,
                    (y - box_height / 2) * height,
                    (x + box_width / 2) * width,
                    (y + box_height / 2) * height,
                ],
                "score": 1.0,
                "label": item["label"],
                "class_name": item["class_name"],
            }
        )
    return detections


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an explicitly in-sample demo video")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--images", type=int, default=12)
    parser.add_argument("--hold-frames", type=int, default=8)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = choose_images(args.dataset, args.images, args.seed)
    clean_path = args.output_dir / "insample_daylight.mp4"
    mild_path = args.output_dir / "insample_demo_mild.mp4"
    clean_writer = open_writer(clean_path, args.fps, (args.width, args.height))
    mild_writer = open_writer(mild_path, args.fps, (args.width, args.height))
    transform = build_lowlight_transform("demo_mild")
    transform.set_random_seed(args.seed)
    replay = None
    records = []
    frame_index = 0

    for image_path, labels in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Cannot read {image_path}")
        image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if replay is None:
            transformed = transform(image=rgb)
            replay = transformed["replay"]
        else:
            transformed = A.ReplayCompose.replay(replay, image=rgb)
        mild = cv2.cvtColor(transformed["image"], cv2.COLOR_RGB2BGR)
        gt = labels_to_detections(labels, args.width, args.height)
        for _ in range(args.hold_frames):
            clean_writer.write(add_panel_title(image, "IN-SAMPLE TRAIN IMAGE | daylight"))
            mild_writer.write(add_panel_title(mild, "IN-SAMPLE DEMO ONLY | synthetic demo_mild"))
            records.append(
                {
                    "frame_index": frame_index,
                    "image_name": image_path.name,
                    "detections": gt,
                }
            )
            frame_index += 1

    clean_writer.release()
    mild_writer.release()
    metadata = {
        "purpose": "In-sample visual demonstration only; not evaluation or generalization evidence",
        "dataset": str(args.dataset.resolve()),
        "split": "train",
        "selection_policy": "Ground-truth object count/size/diversity only; model predictions were not used",
        "selected_images": [image_path.name for image_path, _ in selected],
        "hold_frames": args.hold_frames,
        "fps": args.fps,
        "video": {"width": args.width, "height": args.height, "frames": frame_index},
        "profile": "demo_mild",
        "sampled_replay": json_safe(replay),
        "ground_truth": {"frames": records},
    }
    (args.output_dir / "insample_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata["video"], indent=2))


if __name__ == "__main__":
    main()
