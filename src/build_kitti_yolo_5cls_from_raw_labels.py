import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


KEEP_CLASSES = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 3,
    "Truck": 4,
}


CLASS_NAMES = {
    0: "Car",
    1: "Pedestrian",
    2: "Cyclist",
    3: "Van",
    4: "Truck",
}


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def collect_images(image_dir: Path):
    image_files = []

    for ext in IMAGE_EXTS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return sorted(image_files)


def kitti_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """
    KITTI bbox:
        x1, y1, x2, y2 in pixel coordinates

    YOLO bbox:
        cx, cy, w, h normalized to [0, 1]
    """

    x1 = max(0.0, min(float(img_w - 1), float(x1)))
    y1 = max(0.0, min(float(img_h - 1), float(y1)))
    x2 = max(0.0, min(float(img_w - 1), float(x2)))
    y2 = max(0.0, min(float(img_h - 1), float(y2)))

    box_w = x2 - x1
    box_h = y2 - y1

    if box_w <= 1.0 or box_h <= 1.0:
        return None

    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = box_w / img_w
    h = box_h / img_h

    return cx, cy, w, h


def convert_one_label(raw_label_path: Path, image_path: Path, out_label_path: Path):
    """
    Convert one KITTI label_2 file to YOLO 5-class label.
    """

    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size

    raw_counter = Counter()
    kept_counter = Counter()
    yolo_lines = []

    if raw_label_path.exists():
        text = raw_label_path.read_text(encoding="utf-8").strip()

        if text:
            for line in text.splitlines():
                parts = line.strip().split()

                # KITTI label_2 format:
                # type truncated occluded alpha bbox_left bbox_top bbox_right bbox_bottom ...
                if len(parts) < 8:
                    continue

                cls_name = parts[0]
                raw_counter[cls_name] += 1

                if cls_name not in KEEP_CLASSES:
                    continue

                x1 = float(parts[4])
                y1 = float(parts[5])
                x2 = float(parts[6])
                y2 = float(parts[7])

                yolo_box = kitti_bbox_to_yolo(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    img_w=img_w,
                    img_h=img_h,
                )

                if yolo_box is None:
                    continue

                cls_id = KEEP_CLASSES[cls_name]
                cx, cy, w, h = yolo_box

                yolo_lines.append(
                    f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                )

                kept_counter[cls_name] += 1

    out_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    return {
        "raw_counter": raw_counter,
        "kept_counter": kept_counter,
        "num_kept_objects": len(yolo_lines),
    }


def process_split(
    split_name: str,
    source_image_dir: Path,
    raw_label_dir: Path,
    output_root: Path,
    copy_images: bool,
):
    """
    Build one split:
        source images from existing kitti_yolo/images/train or val
        labels from raw KITTI label_2
    """

    out_image_dir = output_root / "images" / split_name
    out_label_dir = output_root / "labels" / split_name

    ensure_dir(out_image_dir)
    ensure_dir(out_label_dir)

    image_files = collect_images(source_image_dir)

    if not image_files:
        raise RuntimeError(f"No images found in: {source_image_dir}")

    total_raw_counter = Counter()
    total_kept_counter = Counter()

    num_images = 0
    num_empty_labels = 0
    num_missing_raw_labels = 0
    num_objects = 0

    for image_path in tqdm(image_files, desc=f"Build {split_name}"):
        raw_label_path = raw_label_dir / f"{image_path.stem}.txt"
        out_label_path = out_label_dir / f"{image_path.stem}.txt"
        out_image_path = out_image_dir / image_path.name

        if not raw_label_path.exists():
            num_missing_raw_labels += 1

        result = convert_one_label(
            raw_label_path=raw_label_path,
            image_path=image_path,
            out_label_path=out_label_path,
        )

        total_raw_counter.update(result["raw_counter"])
        total_kept_counter.update(result["kept_counter"])
        num_objects += result["num_kept_objects"]

        if result["num_kept_objects"] == 0:
            num_empty_labels += 1

        if copy_images:
            shutil.copy2(image_path, out_image_path)

        num_images += 1

    split_stats = {
        "split": split_name,
        "source_image_dir": str(source_image_dir),
        "num_images": num_images,
        "num_objects": num_objects,
        "num_empty_labels": num_empty_labels,
        "num_missing_raw_labels": num_missing_raw_labels,
        "raw_class_counts": dict(total_raw_counter),
        "kept_class_counts": dict(total_kept_counter),
    }

    return split_stats


def write_data_yaml(output_root: Path):
    yaml_path = output_root / "data.yaml"

    lines = [
        f"path: {str(output_root).replace(chr(92), '/')}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]

    for cls_id, cls_name in CLASS_NAMES.items():
        lines.append(f"  {cls_id}: {cls_name}")

    yaml_path.write_text("\n".join(lines), encoding="utf-8")

    return yaml_path


def write_readme(output_root: Path, stats):
    readme_path = output_root / "README_5cls.txt"

    lines = []
    lines.append("KITTI YOLO 5-class dataset")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Classes:")
    for cls_id, cls_name in CLASS_NAMES.items():
        lines.append(f"{cls_id}: {cls_name}")

    lines.append("")
    lines.append("Notes:")
    lines.append("- This dataset is built from raw KITTI label_2 files.")
    lines.append("- Train/val image split follows the existing kitti_yolo 3-class dataset.")
    lines.append("- DontCare, Misc, Tram, and Person_sitting are ignored.")
    lines.append("- Original kitti_yolo dataset is not overwritten.")
    lines.append("")

    for split_stat in stats["splits"]:
        lines.append(f"[{split_stat['split']}]")
        lines.append(f"images: {split_stat['num_images']}")
        lines.append(f"objects: {split_stat['num_objects']}")
        lines.append(f"empty label files: {split_stat['num_empty_labels']}")
        lines.append(f"missing raw label files: {split_stat['num_missing_raw_labels']}")
        lines.append("kept class counts:")
        for cls_name, count in split_stat["kept_class_counts"].items():
            lines.append(f"  {cls_name}: {count}")
        lines.append("")

    readme_path.write_text("\n".join(lines), encoding="utf-8")

    return readme_path


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Existing 3-class KITTI YOLO dataset root, e.g. D:/New_research/datasets/kitti_yolo"
    )

    parser.add_argument(
        "--raw-labels",
        type=str,
        required=True,
        help="Raw KITTI label_2 directory, e.g. D:/New_research/datasets/kitti_raw/label_2"
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output 5-class dataset root, e.g. D:/New_research/datasets/kitti_yolo_5cls"
    )

    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Do not copy images. Only generate labels and yaml."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if it exists."
    )

    args = parser.parse_args()

    source_root = Path(args.source).resolve()
    raw_label_dir = Path(args.raw_labels).resolve()
    output_root = Path(args.output).resolve()

    if not source_root.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_root}")

    if not raw_label_dir.exists():
        raise FileNotFoundError(f"Raw KITTI label_2 dir not found: {raw_label_dir}")

    source_train_images = source_root / "images" / "train"
    source_val_images = source_root / "images" / "val"

    if not source_train_images.exists():
        raise FileNotFoundError(f"Source train images not found: {source_train_images}")

    if not source_val_images.exists():
        raise FileNotFoundError(f"Source val images not found: {source_val_images}")

    if output_root.exists():
        if args.overwrite:
            shutil.rmtree(output_root)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_root}\n"
                f"Use --overwrite if you want to rebuild it."
            )

    ensure_dir(output_root)

    print("=" * 80)
    print("Build KITTI YOLO 5-class dataset from raw KITTI label_2")
    print("=" * 80)
    print(f"Source 3-class dataset: {source_root}")
    print(f"Raw label_2 dir: {raw_label_dir}")
    print(f"Output 5-class dataset: {output_root}")
    print(f"Copy images: {not args.no_copy_images}")
    print("=" * 80)

    stats = {
        "source_dataset": str(source_root),
        "raw_label_dir": str(raw_label_dir),
        "output_dataset": str(output_root),
        "classes": CLASS_NAMES,
        "ignored_classes": ["DontCare", "Misc", "Tram", "Person_sitting"],
        "splits": [],
    }

    train_stats = process_split(
        split_name="train",
        source_image_dir=source_train_images,
        raw_label_dir=raw_label_dir,
        output_root=output_root,
        copy_images=not args.no_copy_images,
    )

    val_stats = process_split(
        split_name="val",
        source_image_dir=source_val_images,
        raw_label_dir=raw_label_dir,
        output_root=output_root,
        copy_images=not args.no_copy_images,
    )

    stats["splits"].append(train_stats)
    stats["splits"].append(val_stats)

    yaml_path = write_data_yaml(output_root)
    readme_path = write_readme(output_root, stats)

    stats["data_yaml"] = str(yaml_path)
    stats["readme"] = str(readme_path)

    save_json(stats, output_root / "build_stats.json")

    print("=" * 80)
    print("KITTI YOLO 5-class dataset built.")
    print(f"Output: {output_root}")
    print(f"YAML: {yaml_path}")
    print(f"Stats: {output_root / 'build_stats.json'}")
    print("=" * 80)

    for split_stat in stats["splits"]:
        print(f"[{split_stat['split']}]")
        print(f"  images: {split_stat['num_images']}")
        print(f"  objects: {split_stat['num_objects']}")
        print(f"  empty label files: {split_stat['num_empty_labels']}")
        print(f"  missing raw label files: {split_stat['num_missing_raw_labels']}")
        print(f"  kept class counts: {split_stat['kept_class_counts']}")


if __name__ == "__main__":
    main()