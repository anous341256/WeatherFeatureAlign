import argparse
import shutil
from pathlib import Path
from tqdm import tqdm


CONDITIONS = [
    "val_fog_heavy",
    "val_rain_heavy",
    "val_lowlight_medium",
    "val_blur_medium",
    "val_snow_medium",
]


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def collect_files(path: Path, exts):
    files = []
    for ext in exts:
        files.extend(path.glob(f"*{ext}"))
    return sorted(files)


def copy_dir_files(src_dir: Path, dst_dir: Path, exts):
    ensure_dir(dst_dir)
    files = collect_files(src_dir, exts)

    if not files:
        raise RuntimeError(f"No files found in: {src_dir}")

    for f in tqdm(files, desc=f"Copy {src_dir.name}"):
        shutil.copy2(f, dst_dir / f.name)

    return len(files)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source3",
        type=str,
        required=True,
        help="Existing 3-class KITTI YOLO dataset root, e.g. D:/New_research/datasets/kitti_yolo"
    )

    parser.add_argument(
        "--target5",
        type=str,
        required=True,
        help="New 5-class KITTI YOLO dataset root, e.g. D:/New_research/datasets/kitti_yolo_5cls"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing condition dirs"
    )

    args = parser.parse_args()

    source3 = Path(args.source3).resolve()
    target5 = Path(args.target5).resolve()

    if not source3.exists():
        raise FileNotFoundError(f"source3 not found: {source3}")

    if not target5.exists():
        raise FileNotFoundError(f"target5 not found: {target5}")

    label_val_dir = target5 / "labels" / "val"
    if not label_val_dir.exists():
        raise FileNotFoundError(f"5-class val labels not found: {label_val_dir}")

    print("=" * 80)
    print("Prepare KITTI 5-class weather validation sets")
    print("=" * 80)
    print(f"Source 3-class dataset: {source3}")
    print(f"Target 5-class dataset: {target5}")
    print("=" * 80)

    for cond in CONDITIONS:
        src_img_dir = source3 / "images" / cond
        dst_img_dir = target5 / "images" / cond
        dst_label_dir = target5 / "labels" / cond

        if not src_img_dir.exists():
            print(f"Skip missing source image dir: {src_img_dir}")
            continue

        if dst_img_dir.exists() and args.overwrite:
            shutil.rmtree(dst_img_dir)

        if dst_label_dir.exists() and args.overwrite:
            shutil.rmtree(dst_label_dir)

        ensure_dir(dst_img_dir)
        ensure_dir(dst_label_dir)

        num_imgs = copy_dir_files(src_img_dir, dst_img_dir, IMAGE_EXTS)

        # Copy 5-class val labels to condition labels.
        label_files = sorted(label_val_dir.glob("*.txt"))
        for label_file in tqdm(label_files, desc=f"Copy labels {cond}"):
            shutil.copy2(label_file, dst_label_dir / label_file.name)

        print(f"{cond}: images={num_imgs}, labels={len(label_files)}")

    print("=" * 80)
    print("Done.")
    print("=" * 80)


if __name__ == "__main__":
    main()