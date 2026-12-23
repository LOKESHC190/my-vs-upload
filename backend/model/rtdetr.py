from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional during initial setup
    torch = None


class RTDETRDetector:
    """RT-DETR wrapper with a heuristic fallback for local development."""

    def __init__(self, model_path: str | Path | None = None, use_dummy: bool = True) -> None:
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.model_path = Path(model_path) if model_path else None
        self.model: Any | None = None
        self.use_dummy = use_dummy or self.model_path is None

        if self.model_path and self.model_path.exists() and not use_dummy:
            self.model = self._load_model(self.model_path)
            self.use_dummy = self.model is None

    def _load_model(self, model_path: Path) -> Any | None:
        # Replace this with actual RT-DETR loading logic when weights are available.
        _ = model_path
        return None

    def detect_leaf(self, image: np.ndarray) -> dict[str, float | str | tuple[int, int, int, int]]:
        if not self.use_dummy and self.model is not None:
            return self._run_real_model(image)
        return self._dummy_detect_leaf(image)

    def _run_real_model(self, image: np.ndarray) -> dict[str, float | str | tuple[int, int, int, int]]:
        # Placeholder for real RT-DETR inference.
        _ = image
        raise NotImplementedError("Add your RT-DETR inference code here.")

    def _dummy_detect_leaf(self, image: np.ndarray) -> dict[str, float | str | tuple[int, int, int, int]]:
        height, width = image.shape[:2]
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        green_mask = cv2.inRange(
            hsv_image,
            np.array([20, 25, 20], dtype=np.uint8),
            np.array([95, 255, 255], dtype=np.uint8),
        )
        green_mask = cv2.GaussianBlur(green_mask, (7, 7), 0)
        green_mask = cv2.morphologyEx(
            green_mask,
            cv2.MORPH_CLOSE,
            np.ones((9, 9), dtype=np.uint8),
            iterations=2,
        )

        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            contour = max(contours, key=cv2.contourArea)
            contour_area = cv2.contourArea(contour)
            image_area = float(height * width)

            if contour_area > image_area * 0.04:
                x, y, box_width, box_height = cv2.boundingRect(contour)
                confidence = min(0.98, 0.62 + (contour_area / image_area) * 0.45)
                return {
                    "bbox": (x, y, x + box_width, y + box_height),
                    "confidence": round(float(confidence), 2),
                    "label": "tomato_leaf",
                }

        margin_x = max(width // 10, 20)
        margin_y = max(height // 10, 20)
        return {
            "bbox": (margin_x, margin_y, width - margin_x, height - margin_y),
            "confidence": 0.55,
            "label": "tomato_leaf",
        }
