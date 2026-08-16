from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_inference_common import infer_video, render_single_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the five-class detector on a video")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="weather_feature_align")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = infer_video(
        input_video=args.input,
        checkpoint=args.checkpoint,
        model_name=args.model_name,
        output_json=args.output_dir / "predictions.json",
        threshold=args.threshold,
        batch_size=args.batch,
        frame_stride=args.stride,
        max_frames=args.max_frames,
        device_name=args.device,
    )
    render_single_video(args.input, payload, args.output_dir / "annotated.mp4")
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload["stats"], indent=2), encoding="utf-8"
    )
    print(json.dumps(payload["stats"], indent=2))


if __name__ == "__main__":
    main()

