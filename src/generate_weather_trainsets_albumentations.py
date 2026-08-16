import argparse
import json
import random
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


CLASS_NAMES = {
    0: "Car",
    1: "Pedestrian",
    2: "Cyclist",
}


CONDITIONS = [
    "fog_medium",
    "rain_heavy",
    "lowlight_medium",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def get_transform(condition: str):
    """
    Albumentations pixel-level weather transforms.
    These transforms do not change image geometry, so YOLO labels remain unchanged.
    """

    if condition == "fog_medium":
        return A.Compose([
            A.RandomFog(
                fog_coef_range=(0.40, 0.55),
                alpha_coef=0.07,
                p=1.0
            )
        ])

    if condition == "rain_heavy":
        return A.Compose([
            A.RandomRain(
                slant_range=(-20, 20),
                drop_length=30,
                drop_width=2,
                drop_color=(220, 220, 220),
                blur_value=7,
                brightness_coefficient=0.70,
                rain_type="heavy",
                p=1.0
            )
        ])

    if condition == "lowlight_medium":
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=(-0.45, -0.35),
                contrast_limit=(-0.20, -0.10),
                p=1.0
            ),
            A.RandomGamma(
                gamma_limit=(140, 180),
                p=1.0
            )
        ])

    raise ValueError(f"Unknown condition: {condition}")


def collect_images(img_dir: Path):
    image_files = []

    for ext in IMAGE_EXTS:
        image_files.extend(img_dir.glob(f"*{ext}"))

    return sorted(image_files)


def copy_labels(src_label_dir: Path, dst_label_dir: Path):
    ensure_dir(dst_label_dir)

    label_files = sorted(src_label_dir.glob("*.txt"))

    for label_file in tqdm(label_files, desc=f"Copy labels -> {dst_label_dir.name}"):
        shutil.copy2(label_file, dst_label_dir / label_file.name)


def generate_condition(src_img_dir: Path, dst_img_dir: Path, condition: str):
    ensure_dir(dst_img_dir)

    transform = get_transform(condition)

    image_files = collect_images(src_img_dir)

    if not image_files:
        raise RuntimeError(f"No training images found in: {src_img_dir}")

    for img_path in tqdm(image_files, desc=f"Generating train_{condition}"):
        image = cv2.imread(str(img_path))

        if image is None:
            print(f"Warning: failed to read image: {img_path}")
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        augmented = transform(image=image_rgb)
        out_rgb = augmented["image"]

        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        cv2.imwrite(str(dst_img_dir / img_path.name), out_bgr)


def write_weather_aug_yaml(dataset_root: Path):
    """
    Create a YOLO data yaml for weather augmentation training.
    Train includes clean train and synthetic degraded train sets.
    Val remains clean val.

    Later evaluation should still use eval_weather_valsets.py on all validation conditions.
    """
    yaml_path = dataset_root / "data_weather_aug_train.yaml"

    content = [
        f"path: {str(dataset_root).replace(chr(92), '/')}",
        "",
        "train:",
        "  - images/train",
        "  - images/train_fog_medium",
        "  - images/train_rain_heavy",
        "  - images/train_lowlight_medium",
        "",
        "val: images/val",
        "",
        "names:",
    ]

    for cls_id, cls_name in CLASS_NAMES.items():
        content.append(f"  {cls_id}: {cls_name}")

    yaml_path.write_text("\n".join(content), encoding="utf-8")

    return yaml_path


def count_split_images(dataset_root: Path):
    """
    Count images in clean and generated train splits.
    """
    splits = [
        "train",
        "train_fog_medium",
        "train_rain_heavy",
        "train_lowlight_medium",
    ]

    stats = {}

    for split in splits:
        img_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split

        images = collect_images(img_dir) if img_dir.exists() else []
        labels = sorted(label_dir.glob("*.txt")) if label_dir.exists() else []

        stats[split] = {
            "image_dir": str(img_dir),
            "label_dir": str(label_dir),
            "num_images": len(images),
            "num_labels": len(labels),
        }

    return stats


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to KITTI YOLO dataset root, e.g. D:/New_research/datasets/kitti_yolo"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing generated training sets"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    dataset_root = Path(args.dataset).resolve()

    src_img_dir = dataset_root / "images" / "train"
    src_label_dir = dataset_root / "labels" / "train"

    if not src_img_dir.exists():
        raise FileNotFoundError(f"Source train image dir not found: {src_img_dir}")

    if not src_label_dir.exists():
        raise FileNotFoundError(f"Source train label dir not found: {src_label_dir}")

    config = {
        "tool": "Albumentations",
        "purpose": "Generate synthetic weather-augmented training sets for weather augmentation baseline.",
        "seed": args.seed,
        "dataset_root": str(dataset_root),
        "source_images": str(src_img_dir),
        "source_labels": str(src_label_dir),
        "conditions": [],
        "note": (
            "Only training images are degraded. Labels are copied unchanged because "
            "the transforms are pixel-level and do not alter image geometry."
        )
    }

    for condition in CONDITIONS:
        split_name = f"train_{condition}"

        dst_img_dir = dataset_root / "images" / split_name
        dst_label_dir = dataset_root / "labels" / split_name

        if dst_img_dir.exists():
            if args.overwrite:
                shutil.rmtree(dst_img_dir)
            else:
                print(f"Skip existing image directory: {dst_img_dir}")
                print("Use --overwrite if you want to regenerate it.")
        else:
            generate_condition(
                src_img_dir=src_img_dir,
                dst_img_dir=dst_img_dir,
                condition=condition
            )

        if dst_label_dir.exists():
            if args.overwrite:
                shutil.rmtree(dst_label_dir)
                copy_labels(src_label_dir, dst_label_dir)
            else:
                print(f"Skip existing label directory: {dst_label_dir}")
                print("Use --overwrite if you want to recopy it.")
        else:
            copy_labels(src_label_dir, dst_label_dir)

        config["conditions"].append({
            "condition": condition,
            "split_name": split_name,
            "image_dir": str(dst_img_dir),
            "label_dir": str(dst_label_dir),
        })

    yaml_path = write_weather_aug_yaml(dataset_root)
    stats = count_split_images(dataset_root)

    config["generated_yaml"] = str(yaml_path)
    config["split_stats"] = stats

    config_path = dataset_root / "weather_train_generation_albumentations_config.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("=" * 80)
    print("Weather-augmented training sets generated.")
    print(f"Dataset root: {dataset_root}")
    print(f"Training yaml: {yaml_path}")
    print(f"Config saved to: {config_path}")
    print("=" * 80)

    for split, stat in stats.items():
        print(
            f"{split}: "
            f"{stat['num_images']} images, "
            f"{stat['num_labels']} labels"
        )


if __name__ == "__main__":
    main()