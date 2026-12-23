from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
    from torchvision import models, transforms
except ImportError:  # pragma: no cover - optional until the ML stack is installed
    torch = None
    nn = None
    models = None
    transforms = None

from model.labels import folder_label_to_display_name

MODEL_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "model_weights"
DEFAULT_CHECKPOINT_PATH = MODEL_WEIGHTS_DIR / "tomato_resnet18_best.pth"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(num_classes: int, pretrained: bool = True):
    if models is None or nn is None:
        raise ImportError("torch and torchvision are required to build the classifier model.")

    weights = None
    if pretrained:
        try:
            weights = models.ResNet18_Weights.DEFAULT
        except AttributeError:
            weights = None

    try:
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(weights=None)

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def create_transforms(image_size: int = 224):
    if transforms is None:
        raise ImportError("torchvision is required to create classifier transforms.")

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


class TomatoDiseaseClassifier:
    """Loads a trained tomato disease classifier checkpoint when available."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH
        self.model = None
        self.class_names: list[str] = []
        self.eval_transform = None
        self.image_size = 224
        self.mode = "fallback"
        self.load_error: str | None = None
        self._try_load()

    @property
    def is_trained(self) -> bool:
        return self.model is not None

    def _try_load(self) -> None:
        if torch is None or models is None or not self.checkpoint_path.exists():
            return

        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            class_names = checkpoint.get("class_names")
            state_dict = checkpoint.get("state_dict")

            if not class_names or state_dict is None:
                raise ValueError("Checkpoint must contain 'class_names' and 'state_dict'.")

            model = build_model(num_classes=len(class_names), pretrained=False)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            self.image_size = int(checkpoint.get("image_size", 224))
            _, eval_transform = create_transforms(self.image_size)

            self.model = model
            self.class_names = list(class_names)
            self.eval_transform = eval_transform
            self.mode = "trained"
            self.load_error = None
        except Exception as error:  # pragma: no cover - only hit on invalid checkpoints
            self.model = None
            self.class_names = []
            self.eval_transform = None
            self.mode = "fallback"
            self.load_error = str(error)

    def predict(self, leaf_image: np.ndarray) -> dict[str, Any] | None:
        if self.model is None and self.checkpoint_path.exists():
            self._try_load()

        if self.model is None or self.eval_transform is None or torch is None:
            return None

        rgb_image = cv2.cvtColor(leaf_image, cv2.COLOR_BGR2RGB)
        tensor = self.eval_transform(Image.fromarray(rgb_image)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0].detach().cpu()

        predicted_index = int(torch.argmax(probabilities).item())
        predicted_label = self.class_names[predicted_index]
        confidence = float(probabilities[predicted_index].item())
        top_k = min(3, len(self.class_names))
        top_probabilities, top_indices = torch.topk(probabilities, k=top_k)

        healthy_confidence = 0.0
        if "Tomato_healthy" in self.class_names:
            healthy_index = self.class_names.index("Tomato_healthy")
            healthy_confidence = float(probabilities[healthy_index].item())

        margin = confidence
        if top_k > 1:
            margin = float(top_probabilities[0].item() - top_probabilities[1].item())

        return {
            "disease": folder_label_to_display_name(predicted_label),
            "confidence": round(confidence, 4),
            "healthy_confidence": round(healthy_confidence, 4),
            "margin": round(margin, 4),
            "top_predictions": [
                {
                    "disease": folder_label_to_display_name(self.class_names[index]),
                    "confidence": round(float(score), 4),
                }
                for score, index in zip(top_probabilities.tolist(), top_indices.tolist())
            ],
            "prediction_source": "trained_classifier",
        }
