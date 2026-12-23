from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def heuristic_predict_disease(
    leaf_image: np.ndarray,
    disease_mask: np.ndarray,
    severity_percentage: float,
) -> dict[str, str | float]:
    diseased_pixels = disease_mask == 255

    if disease_mask.size == 0 or not np.any(diseased_pixels) or severity_percentage < 2:
        return {"disease": "Healthy", "confidence": 0.97, "prediction_source": "heuristic_fallback"}

    hsv_image = cv2.cvtColor(leaf_image, cv2.COLOR_BGR2HSV)
    hue = hsv_image[:, :, 0]
    saturation = hsv_image[:, :, 1]
    value = hsv_image[:, :, 2]

    yellow_ratio = float(np.mean((hue >= 18) & (hue <= 42) & (saturation >= 35) & diseased_pixels))
    brown_ratio = float(np.mean((hue >= 5) & (hue <= 22) & (value <= 180) & diseased_pixels))
    dark_ratio = float(np.mean((value <= 95) & diseased_pixels))
    green_ratio = float(np.mean((hue >= 35) & (hue <= 95) & (saturation >= 40)))
    edge_density = float(
        np.mean(cv2.Canny(cv2.cvtColor(leaf_image, cv2.COLOR_BGR2GRAY), 80, 160) > 0)
    )

    contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spot_count = len(contours)
    mean_spot_area = (
        float(np.mean([cv2.contourArea(contour) for contour in contours])) if contours else 0.0
    )

    if yellow_ratio > 0.22 and green_ratio < 0.35:
        disease_name = "Tomato Yellow Leaf Curl Virus"
        base_confidence = 0.79
    elif yellow_ratio > 0.15 and edge_density > 0.08 and severity_percentage < 18:
        disease_name = "Tomato Mosaic Virus"
        base_confidence = 0.73
    elif spot_count > 70 and mean_spot_area < 180:
        disease_name = "Bacterial Spot"
        base_confidence = 0.76
    elif spot_count > 35 and brown_ratio > 0.03 and severity_percentage < 28:
        disease_name = "Septoria Leaf Spot"
        base_confidence = 0.75
    elif brown_ratio > 0.08 and severity_percentage >= 18:
        disease_name = "Early Blight"
        base_confidence = 0.78
    elif dark_ratio > 0.18 and severity_percentage >= 25:
        disease_name = "Late Blight"
        base_confidence = 0.79
    elif yellow_ratio > 0.08 and dark_ratio < 0.10 and edge_density < 0.05:
        disease_name = "Leaf Mold"
        base_confidence = 0.72
    elif severity_percentage > 12 and edge_density > 0.09 and brown_ratio > 0.05:
        disease_name = "Target Spot"
        base_confidence = 0.74
    else:
        disease_name = "Spider Mites (Two-Spotted Spider Mite)"
        base_confidence = 0.70

    confidence = min(0.98, base_confidence + (severity_percentage / 100) * 0.16)
    return {
        "disease": disease_name,
        "confidence": round(float(confidence), 2),
        "prediction_source": "heuristic_fallback",
    }


def render_segmented_result(
    original_image: np.ndarray,
    leaf_bbox: tuple[int, int, int, int],
    disease_mask: np.ndarray,
    disease_name: str,
    severity_percentage: float,
) -> np.ndarray:
    x1, y1, x2, y2 = leaf_bbox
    annotated_image = original_image.copy()
    leaf_region = annotated_image[y1:y2, x1:x2]

    if leaf_region.size == 0:
        return annotated_image

    if disease_name == "Healthy" or not np.any(disease_mask == 255):
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (29, 103, 58), 2)
        label = f"{disease_name} | {severity_percentage:.2f}%"
        label_y1 = max(0, y1 - 34)
        label_y2 = max(34, y1)
        label_x2 = min(annotated_image.shape[1] - 1, x1 + 280)
        cv2.rectangle(annotated_image, (x1, label_y1), (label_x2, label_y2), (24, 71, 43), -1)
        cv2.putText(
            annotated_image,
            label,
            (x1 + 10, max(22, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (244, 248, 241),
            2,
            cv2.LINE_AA,
        )
        return annotated_image

    resized_mask = disease_mask
    if resized_mask.shape[:2] != leaf_region.shape[:2]:
        resized_mask = cv2.resize(
            resized_mask,
            (leaf_region.shape[1], leaf_region.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    highlight = np.zeros_like(leaf_region)
    highlight[:] = (36, 97, 234)
    tinted_region = cv2.addWeighted(leaf_region, 0.55, highlight, 0.45, 0)
    leaf_region[resized_mask == 255] = tinted_region[resized_mask == 255]

    contours, _ = cv2.findContours(resized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(leaf_region, contours, -1, (36, 138, 78), 2)
    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (29, 103, 58), 2)

    label = f"{disease_name} | {severity_percentage:.2f}%"
    label_y1 = max(0, y1 - 34)
    label_y2 = max(34, y1)
    label_x2 = min(annotated_image.shape[1] - 1, x1 + 280)
    cv2.rectangle(annotated_image, (x1, label_y1), (label_x2, label_y2), (24, 71, 43), -1)
    cv2.putText(
        annotated_image,
        label,
        (x1 + 10, max(22, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (244, 248, 241),
        2,
        cv2.LINE_AA,
    )

    return annotated_image


def save_result_image(image: np.ndarray, results_dir: Path, file_stem: str) -> Path:
    output_path = results_dir / f"{file_stem}_segmented.png"
    cv2.imwrite(str(output_path), image)
    return output_path
