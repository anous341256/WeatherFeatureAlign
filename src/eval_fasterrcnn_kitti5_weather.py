import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops import misc as misc_nn_ops
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

CLASS_NAMES = {
    1: "Car",
    2: "Pedestrian",
    3: "Cyclist",
    4: "Van",
    5: "Truck",
}

CONDITIONS = {
    "clean": "val",
    "fog_heavy": "val_fog_heavy",
    "rain_heavy": "val_rain_heavy",
    "lowlight_medium": "val_lowlight_medium",
    "blur_medium": "val_blur_medium",
    "snow_medium": "val_snow_medium",
}


def collect_images(image_dir: Path):
    image_files = []
    for ext in IMAGE_EXTS:
        image_files.extend(image_dir.glob(f"*{ext}"))
    return sorted(image_files)


def yolo_to_xyxy(x, y, w, h, img_w, img_h):
    x1 = (x - w / 2) * img_w
    y1 = (y - h / 2) * img_h
    x2 = (x + w / 2) * img_w
    y2 = (y + h / 2) * img_h

    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w - 1, x2))
    y2 = max(0, min(img_h - 1, y2))

    return [x1, y1, x2, y2]


class KITTIDetectionDataset(Dataset):
    def __init__(self, dataset_root: Path, split: str):
        self.dataset_root = dataset_root
        self.split = split

        self.image_dir = dataset_root / "images" / split
        self.label_dir = dataset_root / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"Label dir not found: {self.label_dir}")

        self.image_files = collect_images(self.image_dir)

        if len(self.image_files) == 0:
            raise RuntimeError(f"No images found in {self.image_dir}")

        print(f"[{split}] images: {len(self.image_files)}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        img_tensor = torch.as_tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255.0

        boxes = []
        labels = []

        if label_path.exists():
            text = label_path.read_text(encoding="utf-8").strip()
            if text:
                for line in text.splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue

                    cls_id = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:5])

                    box = yolo_to_xyxy(x, y, w, h, img_w, img_h)

                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue

                    boxes.append(box)
                    labels.append(cls_id + 1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if boxes.numel() == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "image_path": str(img_path),
        }

        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


class BackboneWithFPN(nn.Module):
    def __init__(self, resnet_body: nn.Module, out_channels: int = 256):
        super().__init__()

        return_layers = {
            "layer1": "0",
            "layer2": "1",
            "layer3": "2",
            "layer4": "3",
        }

        in_channels_list = [64, 128, 256, 512]

        self.body = IntermediateLayerGetter(resnet_body, return_layers=return_layers)

        from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )

        self.out_channels = out_channels

    def forward(self, x):
        x = self.body(x)
        x = self.fpn(x)
        return x


def build_resnet18_fasterrcnn(num_classes: int = 6):
    # A complete detector checkpoint is loaded immediately afterwards, so
    # inference/evaluation must not depend on downloading ImageNet weights.
    resnet = models.resnet18(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)

    class ResNetBody(nn.Module):
        def __init__(self, resnet):
            super().__init__()
            self.conv1 = resnet.conv1
            self.bn1 = resnet.bn1
            self.relu = resnet.relu
            self.maxpool = resnet.maxpool
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            return x

    resnet_body = ResNetBody(resnet)
    backbone = BackboneWithFPN(resnet_body, out_channels=256)

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=7,
        sampling_ratio=2,
    )

    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=640,
        max_size=640,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )

    return model


def load_model(checkpoint_path: Path, device):
    model = build_resnet18_fasterrcnn(num_classes=6)

    state = torch.load(checkpoint_path, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    model.to(device)
    model.eval()

    return model


def evaluate_condition(model, dataset_root: Path, condition: str, split: str, output_dir: Path, batch_size: int, workers: int, device):
    dataset = KITTIDetectionDataset(dataset_root, split=split)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
    )

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc=f"Eval {condition}"):
            images = [img.to(device) for img in images]

            outputs = model(images)

            preds_for_metric = []
            targets_for_metric = []

            for output, target in zip(outputs, targets):
                pred = {
                    "boxes": output["boxes"].detach().cpu(),
                    "scores": output["scores"].detach().cpu(),
                    "labels": output["labels"].detach().cpu(),
                }

                tgt = {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                }

                preds_for_metric.append(pred)
                targets_for_metric.append(tgt)

            metric.update(preds_for_metric, targets_for_metric)

    result = metric.compute()

    summary = {
        "condition": condition,
        "split": split,
        "map": float(result["map"]),
        "map_50": float(result["map_50"]),
        "map_75": float(result["map_75"]),
        "mar_100": float(result["mar_100"]),
    }

    # Per-class mAP if available
    if "map_per_class" in result:
        maps = result["map_per_class"].detach().cpu().numpy().tolist()
        classes = result.get("classes", None)

        if classes is not None:
            classes = classes.detach().cpu().numpy().tolist()

            for cls_id, cls_map in zip(classes, maps):
                cls_id = int(cls_id)
                cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                summary[f"{cls_name}_map"] = float(cls_map)

    return summary


def compute_drop(clean_value, value):
    if clean_value is None or value is None:
        return None
    if clean_value == 0:
        return None
    return (clean_value - value) / clean_value * 100.0


def write_csv(rows, path: Path):
    if not rows:
        return

    fieldnames = []

    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("=" * 80)
    print("Evaluate Faster R-CNN weather robustness")
    print("=" * 80)
    print(f"Dataset: {dataset_root}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output: {output_dir}")
    print(f"Device: {device}")
    print("=" * 80)

    model = load_model(checkpoint_path, device)

    rows = []

    for condition, split in CONDITIONS.items():
        if not (dataset_root / "images" / split).exists():
            print(f"Skip missing split: {split}")
            continue

        row = evaluate_condition(
            model=model,
            dataset_root=dataset_root,
            condition=condition,
            split=split,
            output_dir=output_dir,
            batch_size=args.batch,
            workers=args.workers,
            device=device,
        )

        rows.append(row)

    clean = next((r for r in rows if r["condition"] == "clean"), None)

    if clean is not None:
        for row in rows:
            row["map_drop_%"] = compute_drop(clean["map"], row["map"])
            row["map50_drop_%"] = compute_drop(clean["map_50"], row["map_50"])

    write_csv(rows, output_dir / "fasterrcnn_weather_eval_summary.csv")
    save_json(rows, output_dir / "fasterrcnn_weather_eval_summary.json")

    report_path = output_dir / "fasterrcnn_weather_eval_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Faster R-CNN Weather Evaluation Report\n\n")
        f.write(f"Checkpoint: `{checkpoint_path}`\n\n")
        f.write(f"Dataset: `{dataset_root}`\n\n")

        f.write("| Condition | mAP | mAP50 | mAP75 | mAR100 | mAP Drop (%) | mAP50 Drop (%) |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")

        for row in rows:
            f.write(
                f"| {row['condition']} "
                f"| {row['map']:.4f} "
                f"| {row['map_50']:.4f} "
                f"| {row['map_75']:.4f} "
                f"| {row['mar_100']:.4f} "
                f"| {row.get('map_drop_%', 0):.2f} "
                f"| {row.get('map50_drop_%', 0):.2f} |\n"
            )

    print("=" * 80)
    print("Evaluation completed.")
    print(f"CSV: {output_dir / 'fasterrcnn_weather_eval_summary.csv'}")
    print(f"Report: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
