from __future__ import annotations

import numpy as np


def calculate_severity(mask: np.ndarray) -> tuple[float, int, int]:
    total_pixels = int(mask.size)
    disease_pixels = int(np.count_nonzero(mask == 255))

    if total_pixels == 0:
        return 0.0, 0, 0

    severity_percentage = (disease_pixels / total_pixels) * 100
    return round(float(severity_percentage), 2), disease_pixels, total_pixels


def classify_severity(severity_percentage: float) -> str:
    if severity_percentage < 10:
        return "Low"
    if severity_percentage < 30:
        return "Medium"
    return "High"
