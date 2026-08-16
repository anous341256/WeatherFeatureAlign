from __future__ import annotations

import argparse
import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np

from video_inference_common import open_writer


PROFILES = {
    "training_sampled": {
        "brightness_limit": (-0.45, -0.35),
        "contrast_limit": (-0.20, -0.10),
        "gamma_limit": (140, 180),
        "matches_training_recipe": True,
        "description": "Exact lowlight_medium training ranges; one seeded sample.",
    },
    "demo_mild": {
        "brightness_limit": (-0.18, -0.18),
        "contrast_limit": (-0.05, -0.05),
        "gamma_limit": (115, 115),
        "matches_training_recipe": False,
        "description": "Mild deterministic dusk-like degradation for a readable demo.",
    },
}


def build_lowlight_transform(profile: str) -> A.ReplayCompose:
    config = PROFILES[profile]
    return A.ReplayCompose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=config["brightness_limit"],
                contrast_limit=config["contrast_limit"],
                p=1.0,
            ),
            A.RandomGamma(gamma_limit=config["gamma_limit"], p=1.0),
        ]
    )


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, type):
        return f"{value.__module__}.{value.__name__}"
    return value


def add_panel_title(frame: np.ndarray, title: str) -> np.ndarray:
    canvas = frame.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        title,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def make_preview(
    pairs: list[tuple[int, np.ndarray, np.ndarray]], path: Path, profile: str
) -> None:
    rows = []
    for frame_index, source, degraded in pairs:
        source_panel = add_panel_title(source, f"Source daylight | frame {frame_index}")
        degraded_panel = add_panel_title(degraded, f"Synthetic {profile} | fixed replay")
        pair = np.concatenate((source_panel, degraded_panel), axis=1)
        rows.append(cv2.resize(pair, (1280, 360), interpolation=cv2.INTER_AREA))
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.concatenate(rows, axis=0))


def synthesize(
    input_video: Path,
    output_video: Path,
    paired_video: Path,
    metadata_path: Path,
    preview_path: Path,
    seed: int,
    profile: str,
) -> dict:
    if not input_video.exists():
        raise FileNotFoundError(input_video)
    config = PROFILES[profile]
    transform = build_lowlight_transform(profile)
    transform.set_random_seed(seed)
    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    lowlight_writer = open_writer(output_video, fps, (width, height))
    paired_writer = open_writer(paired_video, fps, (width * 2, height))
    replay = None
    frame_index = 0
    source_luma_sum = 0.0
    lowlight_luma_sum = 0.0
    preview_targets = {
        max(0, round((expected_frames - 1) * fraction))
        for fraction in (0.1, 0.35, 0.65, 0.9)
    }
    preview_pairs: list[tuple[int, np.ndarray, np.ndarray]] = []

    while True:
        ok, source_bgr = capture.read()
        if not ok:
            break
        source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
        if replay is None:
            result = transform(image=source_rgb)
            replay = result["replay"]
        else:
            result = A.ReplayCompose.replay(replay, image=source_rgb)
        lowlight_bgr = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
        lowlight_writer.write(lowlight_bgr)
        paired_writer.write(
            np.concatenate(
                (
                    add_panel_title(source_bgr, "Source daylight"),
                    add_panel_title(lowlight_bgr, f"Synthetic {profile}"),
                ),
                axis=1,
            )
        )
        source_luma_sum += float(cv2.cvtColor(source_bgr, cv2.COLOR_BGR2GRAY).mean())
        lowlight_luma_sum += float(cv2.cvtColor(lowlight_bgr, cv2.COLOR_BGR2GRAY).mean())
        if frame_index in preview_targets:
            preview_pairs.append((frame_index, source_bgr.copy(), lowlight_bgr.copy()))
        frame_index += 1

    capture.release()
    lowlight_writer.release()
    paired_writer.release()
    make_preview(preview_pairs, preview_path, profile)
    if frame_index == 0 or replay is None:
        raise RuntimeError("Input video contains no decodable frames")

    metadata = {
        "input_video": str(input_video.resolve()),
        "output_video": str(output_video.resolve()),
        "paired_video": str(paired_video.resolve()),
        "seed": seed,
        "profile": profile,
        "matches_training_recipe": config["matches_training_recipe"],
        "profile_description": config["description"],
        "temporal_policy": "Sample Albumentations parameters once and replay them on every frame",
        "applied_recipe": {
            "RandomBrightnessContrast": {
                "brightness_limit": list(config["brightness_limit"]),
                "contrast_limit": list(config["contrast_limit"]),
            },
            "RandomGamma": {"gamma_limit": list(config["gamma_limit"])},
        },
        "sampled_replay": json_safe(replay),
        "video": {
            "width": width,
            "height": height,
            "fps": fps,
            "expected_frames": expected_frames,
            "written_frames": frame_index,
            "source_mean_luma": source_luma_sum / frame_index,
            "lowlight_mean_luma": lowlight_luma_sum / frame_index,
            "luma_ratio": lowlight_luma_sum / source_luma_sum if source_luma_sum else 0.0,
        },
        "limitations": [
            "The synthetic MP4 has no audio track because OpenCV is used for portable rendering.",
            "This is a temporally stable controlled degradation, not a photorealistic night renderer.",
        ],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a temporally stable lowlight video")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="training_sampled")
    args = parser.parse_args()
    metadata = synthesize(
        args.input,
        args.output,
        args.paired_output,
        args.metadata,
        args.preview,
        args.seed,
        args.profile,
    )
    print(json.dumps(metadata["video"], indent=2))


if __name__ == "__main__":
    main()
