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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def get_transform(condition: str):
    """
    Return an Albumentations transform.
    All transforms here are pixel-level transforms, so YOLO labels remain unchanged.
    """

    if condition == "fog_light":
        return A.Compose([
            A.RandomFog(
                fog_coef_range=(0.25, 0.35),
                alpha_coef=0.04,
                p=1.0
            )
        ])

    if condition == "fog_medium":
        return A.Compose([
            A.RandomFog(
                fog_coef_range=(0.40, 0.55),
                alpha_coef=0.07,
                p=1.0
            )
        ])

    if condition == "fog_heavy":
        return A.Compose([
            A.RandomFog(
                fog_coef_range=(0.65, 0.85),
                alpha_coef=0.10,
                p=1.0
            )
        ])

    if condition == "rain_light":
        return A.Compose([
            A.RandomRain(
                slant_range=(-10, 10),
                drop_length=12,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.90,
                rain_type="drizzle",
                p=1.0
            )
        ])

    if condition == "rain_medium":
        return A.Compose([
            A.RandomRain(
                slant_range=(-15, 15),
                drop_length=20,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=5,
                brightness_coefficient=0.80,
                rain_type="default",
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


def copy_labels(src_label_dir: Path, dst_label_dir: Path):
    ensure_dir(dst_label_dir)

    label_files = sorted(src_label_dir.glob("*.txt"))

    for label_file in tqdm(label_files, desc=f"Copy labels -> {dst_label_dir.name}"):
        shutil.copy2(label_file, dst_label_dir / label_file.name)


def generate_condition(src_img_dir: Path, dst_img_dir: Path, condition: str):
    ensure_dir(dst_img_dir)

    transform = get_transform(condition)

    image_files = []
    for ext in IMAGE_EXTS:
        image_files.extend(src_img_dir.glob(f"*{ext}"))

    image_files = sorted(image_files)

    for img_path in tqdm(image_files, desc=f"Generating {condition}"):
        image = cv2.imread(str(img_path))

        if image is None:
            print(f"Warning: failed to read image: {img_path}")
            continue

        # cv2 reads BGR; Albumentations works fine with numpy image,
        # but RGB conversion makes visual interpretation easier and standard.
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        augmented = transform(image=image_rgb)
        out_rgb = augmented["image"]

        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(dst_img_dir / img_path.name), out_bgr)


def make_yaml(dataset_root: Path, condition: str, class_names: dict):
    yaml_path = dataset_root / f"kitti_{condition}.yaml"

    content = [
        f"path: {str(dataset_root).replace(chr(92), '/')}",
        "",
        "train: images/train",
        f"val: images/val_{condition}",
        "",
        "names:",
    ]

    for idx, name in class_names.items():
        content.append(f"  {idx}: {name}")

    yaml_path.write_text("\n".join(content), encoding="utf-8")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to YOLO dataset root, e.g. D:/New_research/datasets/kitti_yolo"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )
    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    dataset_root = Path(args.dataset).resolve()

    src_img_dir = dataset_root / "images" / "val"
    src_label_dir = dataset_root / "labels" / "val"

    if not src_img_dir.exists():
        raise FileNotFoundError(f"Source val image dir not found: {src_img_dir}")

    if not src_label_dir.exists():
        raise FileNotFoundError(f"Source val label dir not found: {src_label_dir}")

    class_names = {
        0: "Car",
        1: "Pedestrian",
        2: "Cyclist",
    }

    conditions = [
        "fog_light",
        "fog_medium",
        "fog_heavy",
        "rain_light",
        "rain_medium",
        "rain_heavy",
        "lowlight_medium",
    ]

    config = {
        "tool": "Albumentations",
        "seed": args.seed,
        "dataset_root": str(dataset_root),
        "source_images": str(src_img_dir),
        "source_labels": str(src_label_dir),
        "conditions": [],
        "note": "Only validation images are degraded. Labels are copied unchanged because these are pixel-level transforms."
    }

    for condition in conditions:
        split_name = f"val_{condition}"

        dst_img_dir = dataset_root / "images" / split_name
        dst_label_dir = dataset_root / "labels" / split_name

        if dst_img_dir.exists():
            if args.overwrite:
                shutil.rmtree(dst_img_dir)
            else:
                print(f"Skip existing image dir: {dst_img_dir}")
                continue

        if dst_label_dir.exists() and args.overwrite:
            shutil.rmtree(dst_label_dir)

        generate_condition(
            src_img_dir=src_img_dir,
            dst_img_dir=dst_img_dir,
            condition=condition
        )

        copy_labels(
            src_label_dir=src_label_dir,
            dst_label_dir=dst_label_dir
        )

        yaml_path = make_yaml(
            dataset_root=dataset_root,
            condition=condition,
            class_names=class_names
        )

        config["conditions"].append({
            "condition": condition,
            "image_dir": str(dst_img_dir),
            "label_dir": str(dst_label_dir),
            "yaml": str(yaml_path),
        })

    config_path = dataset_root / "weather_generation_albumentations_config.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("=" * 80)
    print("Albumentations weather validation sets generated.")
    print(f"Dataset root: {dataset_root}")
    print(f"Config saved to: {config_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()