from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_upload_bytes(file_bytes: bytes, upload_dir: Path, filename: str) -> Path:
    suffix = Path(filename).suffix.lower() or ".png"
    upload_path = upload_dir / f"{uuid4().hex}{suffix}"
    upload_path.write_bytes(file_bytes)
    return upload_path


def read_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unable to read the uploaded image. Please try a different file.")
    return image


def clamp_bbox(
    bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(int(x1), image_width - 1))
    y1 = max(0, min(int(y1), image_height - 1))
    x2 = max(1, min(int(x2), image_width))
    y2 = max(1, min(int(y2), image_height))

    if x2 <= x1:
        x2 = min(image_width, x1 + 1)
    if y2 <= y1:
        y2 = min(image_height, y1 + 1)

    return x1, y1, x2, y2


def crop_image(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float = 0.03,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, width, height)

    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)

    adjusted_bbox = clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)
    ax1, ay1, ax2, ay2 = adjusted_bbox
    crop = image[ay1:ay2, ax1:ax2].copy()
    return crop, adjusted_bbox
