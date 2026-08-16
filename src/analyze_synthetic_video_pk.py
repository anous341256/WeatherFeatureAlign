from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_inference_common import agreement_statistics


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def retention(clean: dict, lowlight: dict) -> dict:
    agreement = agreement_statistics(clean, lowlight)
    clean_count = agreement["baseline_detections"]
    lowlight_count = agreement["predictive_detections"]
    return {
        **agreement,
        "clean_to_lowlight_retention": agreement["matched_detections"] / clean_count if clean_count else 1.0,
        "lowlight_supported_by_clean": agreement["matched_detections"] / lowlight_count if lowlight_count else 1.0,
    }


def write_report(path: Path, summary: dict) -> None:
    runs = summary["runs"]
    consistency = summary["clean_to_lowlight_consistency"]
    labeled = summary["labeled_lowlight_accuracy"]
    lines = [
        "# Controlled synthetic-lowlight video PK",
        "",
        "The source and degraded videos have identical geometry. The degradation uses the project's exact `lowlight_medium` Albumentations recipe, with one seeded parameter sample replayed across every frame to prevent artificial flicker.",
        "",
        "## Video inference statistics",
        "",
        "| Model | Domain | Frames | Detections | Det/frame | Mean confidence | Model FPS |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_key, model_label in (("baseline", "ImageNet baseline"), ("predictive", "Predictive aligned")):
        for domain in ("daylight", "synthetic_lowlight"):
            stats = runs[model_key][domain]["stats"]
            lines.append(
                f"| {model_label} | {domain} | {stats['processed_frames']} | {stats['total_detections']} | {stats['detections_per_frame']:.3f} | {stats['mean_confidence']:.3f} | {stats['model_fps']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Clean-to-lowlight consistency (not accuracy)",
            "",
            "A detection is retained when a same-class lowlight box matches its daylight counterpart at IoU >= 0.5. Daylight detections are a pseudo-reference, not ground truth.",
            "",
            "| Model | Matched | Daylight count | Lowlight count | Retention vs daylight | Lowlight supported by daylight | Set Jaccard |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model_key, model_label in (("baseline", "ImageNet baseline"), ("predictive", "Predictive aligned")):
        item = consistency[model_key]
        lines.append(
            f"| {model_label} | {item['matched_detections']} | {item['baseline_detections']} | {item['predictive_detections']} | {item['clean_to_lowlight_retention']:.3f} | {item['lowlight_supported_by_clean']:.3f} | {item['agreement_jaccard']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Labeled lowlight accuracy (decision evidence)",
            "",
            "| Baseline mAP | Predictive mAP | Absolute delta | Relative change |",
            "|---:|---:|---:|---:|",
            f"| {labeled['imagenet_map']:.4f} | {labeled['predictive_map']:.4f} | {labeled['map_delta']:+.4f} | {labeled['map_relative_change_percent']:+.2f}% |",
            "",
            "Only the labeled KITTI-derived validation set supports an accuracy claim. The synthetic video adds temporal and qualitative evidence, while the retention metric measures prediction stability rather than correctness.",
            "",
            "## Interpretation",
            "",
            f"The predictive model retains {consistency['predictive']['matched_detections']} daylight detections under low light versus {consistency['baseline']['matched_detections']} for the baseline. Of the lowlight boxes, {consistency['predictive']['lowlight_supported_by_clean']:.1%} from the predictive model and {consistency['baseline']['lowlight_supported_by_clean']:.1%} from the baseline match a same-model daylight box.",
            "",
            "Both models still collapse under this severe sampled transform: fewer than 2% of daylight detections are retained. The supported conclusion is therefore relative robustness within the synthetic domain, not satisfactory night-driving performance or real-night generalization.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze paired daylight/lowlight inference")
    parser.add_argument("--day-dir", type=Path, required=True)
    parser.add_argument("--lowlight-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--labeled-comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    day_baseline = load_json(args.day_dir / "baseline_predictions.json")
    day_predictive = load_json(args.day_dir / "predictive_predictions.json")
    low_baseline = load_json(args.lowlight_dir / "baseline_predictions.json")
    low_predictive = load_json(args.lowlight_dir / "predictive_predictions.json")
    labeled_rows = load_json(args.labeled_comparison)
    labeled = next((row for row in labeled_rows if row["condition"] == "lowlight_medium"), None)
    if labeled is None:
        raise RuntimeError("lowlight_medium row not found in labeled comparison")
    summary = {
        "degradation_metadata": load_json(args.metadata),
        "runs": {
            "baseline": {"daylight": {"stats": day_baseline["stats"]}, "synthetic_lowlight": {"stats": low_baseline["stats"]}},
            "predictive": {"daylight": {"stats": day_predictive["stats"]}, "synthetic_lowlight": {"stats": low_predictive["stats"]}},
        },
        "clean_to_lowlight_consistency": {
            "baseline": retention(day_baseline, low_baseline),
            "predictive": retention(day_predictive, low_predictive),
        },
        "lowlight_cross_model_agreement": agreement_statistics(low_baseline, low_predictive),
        "labeled_lowlight_accuracy": labeled,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(args.output_dir / "REPORT.md", summary)
    print(args.output_dir / "REPORT.md")


if __name__ == "__main__":
    main()
