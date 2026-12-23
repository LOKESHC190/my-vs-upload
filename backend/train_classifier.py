from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from model.disease_classifier import (
    DEFAULT_CHECKPOINT_PATH,
    MODEL_WEIGHTS_DIR,
    build_model,
    create_transforms,
)
from model.labels import folder_label_to_display_name, get_dataset_class_dirs

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class TomatoFolderDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform=None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def collect_class_samples(
    dataset_root: Path,
    max_images_per_class: int | None = None,
) -> dict[str, list[Path]]:
    class_samples: dict[str, list[Path]] = {}

    for class_dir in get_dataset_class_dirs(dataset_root):
        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if max_images_per_class is not None:
            image_paths = image_paths[:max_images_per_class]

        if image_paths:
            class_samples[class_dir.name] = image_paths

    if not class_samples:
        raise FileNotFoundError(
            f"No tomato image folders were found under {dataset_root}. "
            "Expected folders like Tomato_Bacterial_spot, Tomato_Early_blight, etc."
        )

    return class_samples


def split_class_samples(
    class_samples: dict[str, list[Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[str], dict[str, list[tuple[Path, int]]]]:
    rng = random.Random(seed)
    class_names = list(class_samples.keys())
    split_samples: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    for class_index, class_name in enumerate(class_names):
        image_paths = list(class_samples[class_name])
        rng.shuffle(image_paths)
        total_images = len(image_paths)

        train_count = max(1, int(total_images * train_ratio))
        val_count = max(1, int(total_images * val_ratio))
        test_count = total_images - train_count - val_count

        while test_count < 1 and train_count > 1:
            train_count -= 1
            test_count = total_images - train_count - val_count

        while test_count < 1 and val_count > 1:
            val_count -= 1
            test_count = total_images - train_count - val_count

        if test_count < 1:
            test_count = 1
            train_count = max(1, total_images - val_count - test_count)

        train_paths = image_paths[:train_count]
        val_paths = image_paths[train_count : train_count + val_count]
        test_paths = image_paths[train_count + val_count :]

        if not test_paths:
            test_paths = image_paths[-1:]
            train_paths = image_paths[:-1]

        split_samples["train"].extend((path, class_index) for path in train_paths)
        split_samples["val"].extend((path, class_index) for path in val_paths)
        split_samples["test"].extend((path, class_index) for path in test_paths)

    return class_names, split_samples


def compute_class_weights(class_names: list[str], split_samples: list[tuple[Path, int]]) -> torch.Tensor:
    counts = defaultdict(int)

    for _, class_index in split_samples:
        counts[class_index] += 1

    weights = [1.0 / max(counts[index], 1) for index in range(len(class_names))]
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model,
    loader: DataLoader,
    criterion,
    device: str,
    optimizer=None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(mode=is_training)

    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if is_training:
            loss.backward()
            optimizer.step()

        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_items += labels.size(0)
        total_loss += float(loss.item()) * labels.size(0)

    average_loss = total_loss / max(total_items, 1)
    accuracy = total_correct / max(total_items, 1)
    return average_loss, accuracy


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Train a tomato leaf disease classifier from the uploaded class folders."
    )
    parser.add_argument("--data-dir", type=Path, default=project_root)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-images-per-class", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    class_samples = collect_class_samples(args.data_dir, args.max_images_per_class)
    class_names, split_samples = split_class_samples(
        class_samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    train_transform, eval_transform = create_transforms(args.image_size)

    train_dataset = TomatoFolderDataset(split_samples["train"], transform=train_transform)
    val_dataset = TomatoFolderDataset(split_samples["val"], transform=eval_transform)
    test_dataset = TomatoFolderDataset(split_samples["test"], transform=eval_transform)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
    )

    class_weights = compute_class_weights(class_names, split_samples["train"]).to(device)
    model = build_model(num_classes=len(class_names), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=2)

    history: list[dict[str, float]] = []
    best_val_accuracy = -1.0
    start_time = time.time()

    print("Training classes:")
    for class_name in class_names:
        print(f"  - {class_name} -> {folder_label_to_display_name(class_name)} ({len(class_samples[class_name])} images)")

    print(
        f"Device: {device} | Train: {len(train_dataset)} | Val: {len(val_dataset)} | "
        f"Test: {len(test_dataset)}"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_accuracy = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val_accuracy)

        epoch_summary = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_accuracy, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_accuracy, 4),
        }
        history.append(epoch_summary)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "display_names": [folder_label_to_display_name(name) for name in class_names],
                    "image_size": args.image_size,
                    "model_name": "resnet18",
                    "val_accuracy": val_accuracy,
                    "data_dir": str(args.data_dir),
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint to {checkpoint_path}")

    best_checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["state_dict"])

    test_loss, test_accuracy = run_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    metrics_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_metrics.json")
    metrics_payload = {
        "checkpoint_path": str(checkpoint_path),
        "device": device,
        "epochs": args.epochs,
        "duration_seconds": round(time.time() - start_time, 2),
        "best_val_accuracy": round(best_val_accuracy, 4),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_accuracy, 4),
        "class_names": class_names,
        "display_names": [folder_label_to_display_name(name) for name in class_names],
        "history": history,
        "args": vars(args),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, default=str), encoding="utf-8")

    print(
        f"Finished training in {metrics_payload['duration_seconds']}s | "
        f"best_val_acc={best_val_accuracy:.4f} | test_acc={test_accuracy:.4f}"
    )
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
