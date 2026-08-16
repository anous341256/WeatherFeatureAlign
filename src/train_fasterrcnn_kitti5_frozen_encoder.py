import argparse
import csv
import json
import random
from datetime import datetime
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
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.ops import misc as misc_nn_ops
from tqdm import tqdm


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

CLASS_NAMES = {
    1: "Car",
    2: "Pedestrian",
    3: "Cyclist",
    4: "Van",
    5: "Truck",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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
    """
    YOLO-format KITTI 3-class dataset.

    YOLO labels:
        0: Car
        1: Pedestrian
        2: Cyclist

    Faster R-CNN labels:
        0: background
        1: Car
        2: Pedestrian
        3: Cyclist
    """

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

        img_tensor = (
            torch.as_tensor(np.array(img), dtype=torch.float32)
            .permute(2, 0, 1)
            / 255.0
        )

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
                    if cls_id < 0 or cls_id > 4:
                        raise ValueError(
                            f"Invalid class id {cls_id} in {label_path}. "
                            "Expected class ids are 0-4 for KITTI 5-class."
                        )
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

        area = torch.zeros((boxes.shape[0],), dtype=torch.float32)
        if boxes.shape[0] > 0:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        iscrowd = torch.zeros((boxes.shape[0],), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd,
            "image_path": str(img_path),
        }

        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


class BackboneWithFPN(nn.Module):
    """
    ResNet18 body + FPN backbone.
    """

    def __init__(self, resnet_body: nn.Module, out_channels: int = 256):
        super().__init__()

        return_layers = {
            "layer1": "0",
            "layer2": "1",
            "layer3": "2",
            "layer4": "3",
        }

        in_channels_list = [64, 128, 256, 512]

        self.body = IntermediateLayerGetter(
            resnet_body,
            return_layers=return_layers,
        )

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


class ResNetBody(nn.Module):
    """
    ResNet18 body without avgpool/fc.
    Kept as named modules so predictive student weights can be mapped.
    """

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


def load_predictive_student_into_resnet18(resnet_body: ResNetBody, student_path: Path):
    """
    Load student_encoder.pth from degraded-to-clean feature prediction pretraining.

    Pretraining keys:
        features.0.* -> conv1.*
        features.1.* -> bn1.*
        features.4.* -> layer1.*
        features.5.* -> layer2.*
        features.6.* -> layer3.*
        features.7.* -> layer4.*
    """

    state = torch.load(student_path, map_location="cpu")

    if isinstance(state, dict) and "student_state_dict" in state:
        state = state["student_state_dict"]

    mapped = {}

    prefix_map = {
        "features.0.": "conv1.",
        "features.1.": "bn1.",
        "features.4.": "layer1.",
        "features.5.": "layer2.",
        "features.6.": "layer3.",
        "features.7.": "layer4.",
    }

    for k, v in state.items():
        new_key = None

        for old_prefix, new_prefix in prefix_map.items():
            if k.startswith(old_prefix):
                new_key = new_prefix + k[len(old_prefix):]
                break

        if new_key is not None:
            mapped[new_key] = v

    missing, unexpected = resnet_body.load_state_dict(mapped, strict=False)

    print("=" * 80)
    print("Loaded predictive student encoder into ResNet18 body.")
    print(f"Student path: {student_path}")
    print(f"Loaded keys: {len(mapped)}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")
    print("=" * 80)

    return resnet_body


def freeze_resnet_body(model: FasterRCNN):
    """
    Freeze only ResNet18 body:
        conv1 / bn1 / layer1 / layer2 / layer3 / layer4

    Keep trainable:
        FPN / RPN / ROI heads / classifier / regressor
    """

    frozen_params = 0
    trainable_params = 0

    for name, param in model.backbone.body.named_parameters():
        param.requires_grad = False
        frozen_params += param.numel()

    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params += param.numel()

    print("=" * 80)
    print("Frozen encoder/body parameters.")
    print("Frozen: conv1 / bn1 / layer1 / layer2 / layer3 / layer4")
    print("Trainable: FPN / RPN / ROI head / box classifier / box regressor")
    print(f"Frozen parameters: {frozen_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 80)

    return model


def build_resnet18_fasterrcnn_frozen(init_type: str, student_path: str = None, num_classes: int = 6):
    """
    Build Faster R-CNN + ResNet18-FPN.

    init_type:
        imagenet
        predictive

    The encoder/body is frozen after loading initialization.
    """

    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        resnet = models.resnet18(
            weights=weights,
            norm_layer=misc_nn_ops.FrozenBatchNorm2d,
        )
    except AttributeError:
        resnet = models.resnet18(
            pretrained=True,
            norm_layer=misc_nn_ops.FrozenBatchNorm2d,
        )

    resnet_body = ResNetBody(resnet)

    if init_type == "imagenet":
        print("Using ImageNet-pretrained ResNet18 encoder.")
    elif init_type == "predictive":
        if student_path is None:
            raise ValueError("--student is required when --init predictive")
        resnet_body = load_predictive_student_into_resnet18(
            resnet_body=resnet_body,
            student_path=Path(student_path),
        )
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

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

    model = freeze_resnet_body(model)

    return model


def train_one_epoch(model, dataloader, optimizer, device, epoch):
    model.train()

    total_loss = 0.0
    total_classifier = 0.0
    total_box_reg = 0.0
    total_objectness = 0.0
    total_rpn_box = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for images, targets in pbar:
        images = [img.to(device) for img in images]

        targets_device = []
        for t in targets:
            td = {}
            for k, v in t.items():
                if torch.is_tensor(v):
                    td[k] = v.to(device)
            targets_device.append(td)

        loss_dict = model(images, targets_device)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        loss_value = float(losses.item())

        total_loss += loss_value
        total_classifier += float(loss_dict.get("loss_classifier", torch.tensor(0.0)).item())
        total_box_reg += float(loss_dict.get("loss_box_reg", torch.tensor(0.0)).item())
        total_objectness += float(loss_dict.get("loss_objectness", torch.tensor(0.0)).item())
        total_rpn_box += float(loss_dict.get("loss_rpn_box_reg", torch.tensor(0.0)).item())

        num_batches += 1

        pbar.set_postfix({
            "loss": f"{loss_value:.4f}",
            "avg": f"{total_loss / num_batches:.4f}",
        })

    return {
        "epoch": epoch,
        "loss": total_loss / max(1, num_batches),
        "loss_classifier": total_classifier / max(1, num_batches),
        "loss_box_reg": total_box_reg / max(1, num_batches),
        "loss_objectness": total_objectness / max(1, num_batches),
        "loss_rpn_box_reg": total_rpn_box / max(1, num_batches),
    }


def save_csv(rows, path: Path):
    if not rows:
        return

    fieldnames = list(rows[0].keys())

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
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument(
        "--init",
        type=str,
        required=True,
        choices=["imagenet", "predictive"],
        help="Encoder initialization type"
    )

    parser.add_argument(
        "--student",
        type=str,
        default=None,
        help="Path to predictive student_encoder.pth"
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    set_seed(args.seed)

    dataset_root = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("=" * 80)
    print("Train Faster R-CNN + Frozen ResNet18 Encoder on KITTI 5-class")
    print("=" * 80)
    print(f"Dataset: {dataset_root}")
    print(f"Output: {output_dir}")
    print(f"Init: {args.init}")
    print(f"Student: {args.student}")
    print(f"Device: {device}")
    print("=" * 80)

    train_dataset = KITTIDetectionDataset(dataset_root, split="train")

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
        worker_init_fn=seed_worker,
        generator=g,
    )

    model = build_resnet18_fasterrcnn_frozen(
        init_type=args.init,
        student_path=args.student,
        num_classes=6,
    )

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]

    print("=" * 80)
    print(f"Optimizer trainable parameter tensors: {len(params)}")
    print("=" * 80)

    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=8,
        gamma=0.1,
    )

    config = {
        "model": "Faster R-CNN + ResNet18-FPN",
        "experiment": "frozen_encoder_downstream_detection",
        "dataset": str(dataset_root),
        "train_split": "train",
        "num_classes": 6,
        "classes": CLASS_NAMES,
        "init": args.init,
        "student": args.student,
        "encoder_frozen": True,
        "frozen_modules": "conv1/bn1/layer1/layer2/layer3/layer4",
        "trainable_modules": "FPN/RPN/ROI heads/box classifier/box regressor",
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "deterministic": True,
        "cudnn_benchmark": False,
        "device": str(device),
        "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_json(config, output_dir / "train_config.json")

    history = []
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        row = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        scheduler.step()

        history.append(row)
        save_csv(history, output_dir / "train_loss.csv")

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"loss={row['loss']:.4f} "
            f"cls={row['loss_classifier']:.4f} "
            f"box={row['loss_box_reg']:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": row["loss"],
            "config": config,
        }

        torch.save(checkpoint, output_dir / "latest_checkpoint.pth")

        if row["loss"] < best_loss:
            best_loss = row["loss"]
            torch.save(checkpoint, output_dir / "best_checkpoint.pth")
            torch.save(model.state_dict(), output_dir / "model_best.pth")
            print(f"Saved best model. Best loss: {best_loss:.4f}")

    config["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    config["best_loss"] = best_loss
    save_json(config, output_dir / "train_config.json")

    print("=" * 80)
    print("Frozen-encoder training completed.")
    print(f"Output directory: {output_dir}")
    print(f"Best loss: {best_loss:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()