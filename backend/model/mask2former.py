from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional during initial setup
    torch = None


class Mask2FormerSegmenter:
    """Mask2Former wrapper with a color-based fallback segmentation strategy."""

    def __init__(self, model_path: str | Path | None = None, use_dummy: bool = True) -> None:
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.model_path = Path(model_path) if model_path else None
        self.model: Any | None = None
        self.use_dummy = use_dummy or self.model_path is None

        if self.model_path and self.model_path.exists() and not use_dummy:
            self.model = self._load_model(self.model_path)
            self.use_dummy = self.model is None

    def _load_model(self, model_path: Path) -> Any | None:
        # Replace this with actual Mask2Former loading logic when weights are available.
        _ = model_path
        return None

    def segment_leaf(self, leaf_image: np.ndarray) -> dict[str, np.ndarray | float]:
        if not self.use_dummy and self.model is not None:
            return self._run_real_model(leaf_image)
        return self._dummy_segment_leaf(leaf_image)

    def _run_real_model(self, leaf_image: np.ndarray) -> dict[str, np.ndarray | float]:
        # Placeholder for real Mask2Former inference.
        _ = leaf_image
        raise NotImplementedError("Add your Mask2Former inference code here.")

    def _dummy_segment_leaf(self, leaf_image: np.ndarray) -> dict[str, np.ndarray | float]:
        if leaf_image.size == 0:
            return {"mask": np.zeros((1, 1), dtype=np.uint8), "confidence": 0.0}

        hsv_image = cv2.cvtColor(leaf_image, cv2.COLOR_BGR2HSV)
        gray_image = cv2.cvtColor(leaf_image, cv2.COLOR_BGR2GRAY)

        leaf_mask = cv2.inRange(
            hsv_image,
            np.array([20, 20, 20], dtype=np.uint8),
            np.array([95, 255, 255], dtype=np.uint8),
        )

        if np.count_nonzero(leaf_mask) < leaf_image.shape[0] * leaf_image.shape[1] * 0.08:
            leaf_mask = np.full(leaf_image.shape[:2], 255, dtype=np.uint8)

        yellow_brown_mask = cv2.inRange(
            hsv_image,
            np.array([5, 35, 20], dtype=np.uint8),
            np.array([35, 255, 255], dtype=np.uint8),
        )
        low_value_mask = cv2.inRange(
            hsv_image,
            np.array([0, 0, 0], dtype=np.uint8),
            np.array([180, 255, 95], dtype=np.uint8),
        )
        green_band_mask = cv2.inRange(
            hsv_image,
            np.array([35, 30, 20], dtype=np.uint8),
            np.array([95, 255, 255], dtype=np.uint8),
        )
        dark_spot_mask = cv2.bitwise_and(low_value_mask, cv2.bitwise_not(green_band_mask))
        texture_mask = cv2.adaptiveThreshold(
            gray_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            4,
        )

        disease_mask = cv2.bitwise_or(yellow_brown_mask, dark_spot_mask)
        disease_mask = cv2.bitwise_or(disease_mask, texture_mask)
        disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)
        disease_mask = cv2.morphologyEx(
            disease_mask,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        disease_mask = cv2.morphologyEx(
            disease_mask,
            cv2.MORPH_CLOSE,
            np.ones((7, 7), dtype=np.uint8),
            iterations=2,
        )

        min_region = max(30, int(leaf_image.shape[0] * leaf_image.shape[1] * 0.002))
        contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(disease_mask)

        for contour in contours:
            if cv2.contourArea(contour) >= min_region:
                cv2.drawContours(filtered_mask, [contour], -1, 255, thickness=cv2.FILLED)

        if np.count_nonzero(filtered_mask) == 0:
            confidence = 0.92
        else:
            leaf_pixels = max(np.count_nonzero(leaf_mask), 1)
            coverage = np.count_nonzero(filtered_mask) / leaf_pixels
            confidence = min(0.96, 0.74 + coverage * 0.45)

        return {"mask": filtered_mask, "confidence": round(float(confidence), 2)}
