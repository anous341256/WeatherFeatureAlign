from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODEL_NAMES = ("imagenet_frozen", "predictive_frozen")


def load_rows(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["condition"]: row for row in rows}


def percent_change(new: float, old: float) -> float:
    return 100.0 * (new - old) / old if old else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    sources = {
        name: root / name / "fasterrcnn_weather_eval_summary.json"
        for name in MODEL_NAMES
    }
    missing = [str(path) for path in sources.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing evaluation summaries: " + ", ".join(missing))

    baseline = load_rows(sources["imagenet_frozen"])
    predictive = load_rows(sources["predictive_frozen"])
    if baseline.keys() != predictive.keys():
        raise ValueError("Evaluation conditions do not match between models")

    rows = []
    class_rows = []
    class_metric_keys = [
        key for key in baseline["clean"] if key.endswith("_map") and key != "map"
    ]
    for condition in baseline:
        base = baseline[condition]
        pred = predictive[condition]
        rows.append(
            {
                "condition": condition,
                "imagenet_map": base["map"],
                "predictive_map": pred["map"],
                "map_delta": pred["map"] - base["map"],
                "map_relative_change_percent": percent_change(pred["map"], base["map"]),
                "imagenet_map50": base["map_50"],
                "predictive_map50": pred["map_50"],
                "map50_delta": pred["map_50"] - base["map_50"],
                "map50_relative_change_percent": percent_change(pred["map_50"], base["map_50"]),
            }
        )
        for metric_key in class_metric_keys:
            class_rows.append(
                {
                    "condition": condition,
                    "class": metric_key.removesuffix("_map"),
                    "imagenet_map": base[metric_key],
                    "predictive_map": pred[metric_key],
                    "map_delta": pred[metric_key] - base[metric_key],
                    "map_relative_change_percent": percent_change(
                        pred[metric_key], base[metric_key]
                    ),
                }
            )

    output_json = root / "comparison.json"
    output_csv = root / "comparison.csv"
    output_md = root / "comparison.md"
    class_output_json = root / "class_comparison.json"
    class_output_csv = root / "class_comparison.csv"
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    class_output_json.write_text(json.dumps(class_rows, indent=2), encoding="utf-8")
    with class_output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=class_rows[0].keys())
        writer.writeheader()
        writer.writerows(class_rows)

    lines = [
        "# Five-class frozen-encoder weather comparison",
        "",
        "Both models use the same detector, split, evaluation code, and frozen-encoder protocol.",
        "Positive deltas favor the predictive degraded-to-clean encoder.",
        "",
        "| Condition | ImageNet mAP | Predictive mAP | Delta | Relative change | ImageNet mAP50 | Predictive mAP50 | Delta | Relative change |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {condition} | {imagenet_map:.4f} | {predictive_map:.4f} | "
            "{map_delta:+.4f} | {map_relative_change_percent:+.2f}% | "
            "{imagenet_map50:.4f} | {predictive_map50:.4f} | "
            "{map50_delta:+.4f} | {map50_relative_change_percent:+.2f}% |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Per-class mAP",
            "",
            "| Condition | Class | ImageNet mAP | Predictive mAP | Delta | Relative change |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in class_rows:
        lines.append(
            "| {condition} | {class} | {imagenet_map:.4f} | {predictive_map:.4f} | "
            "{map_delta:+.4f} | {map_relative_change_percent:+.2f}% |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Scope note",
            "",
            "The adverse domains are synthetic transformations aligned to the same KITTI frames; these results do not by themselves demonstrate real-night domain transfer.",
        ]
    )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output_md)


if __name__ == "__main__":
    main()
