from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from model.disease_classifier import DEFAULT_CHECKPOINT_PATH, TomatoDiseaseClassifier
from model.mask2former import Mask2FormerSegmenter
from model.rtdetr import RTDETRDetector
from utils.preprocess import (
    crop_image,
    ensure_directories,
    is_allowed_file,
    read_image,
    save_upload_bytes,
)
from utils.segment import heuristic_predict_disease, render_segmented_result, save_result_image
from utils.severity import calculate_severity, classify_severity

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
DISEASE_INFO_PATH = BASE_DIR / "data" / "disease_info.json"

ensure_directories(UPLOADS_DIR, RESULTS_DIR)

HEALTHY_CLASS_NAME = "Healthy"
HEALTHY_OVERRIDE_MIN_PROBABILITY = 0.25
LOW_CONFIDENCE_DISEASE_THRESHOLD = 0.65
HEALTHY_OVERRIDE_MIN_GREEN_RATIO = 0.4


def load_disease_info() -> dict[str, dict[str, str]]:
    with DISEASE_INFO_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def should_override_to_healthy(
    disease_prediction: dict[str, Any],
    leaf_green_ratio: float,
) -> bool:
    disease_name = str(disease_prediction.get("disease", ""))
    if disease_name == HEALTHY_CLASS_NAME:
        return True

    prediction_confidence = float(disease_prediction.get("confidence", 0.0))
    healthy_confidence = float(disease_prediction.get("healthy_confidence", 0.0))

    if (
        prediction_confidence <= LOW_CONFIDENCE_DISEASE_THRESHOLD
        and healthy_confidence >= HEALTHY_OVERRIDE_MIN_PROBABILITY
        and leaf_green_ratio >= HEALTHY_OVERRIDE_MIN_GREEN_RATIO
    ):
        return True

    return False


def build_healthy_prediction(disease_prediction: dict[str, Any]) -> dict[str, Any]:
    healthy_confidence = float(disease_prediction.get("healthy_confidence", 0.0))
    disease_confidence = float(disease_prediction.get("confidence", 0.0))
    healthy_score = max(healthy_confidence, 1.0 - disease_confidence)

    return {
        **disease_prediction,
        "disease": HEALTHY_CLASS_NAME,
        "confidence": round(healthy_score, 4),
        "prediction_source": f"{disease_prediction.get('prediction_source', 'classifier')}_healthy_override",
    }


def clear_disease_mask(mask: np.ndarray) -> np.ndarray:
    return np.zeros_like(mask, dtype=np.uint8)


def calculate_leaf_green_ratio(leaf_image: np.ndarray) -> float:
    hsv_image = cv2.cvtColor(leaf_image, cv2.COLOR_BGR2HSV)
    hue = hsv_image[:, :, 0]
    saturation = hsv_image[:, :, 1]
    value = hsv_image[:, :, 2]

    green_pixels = (hue >= 35) & (hue <= 95) & (saturation >= 40) & (value >= 40)
    return float(np.mean(green_pixels))


def analyze_image_upload(
    request: Request,
    *,
    filename: str,
    file_bytes: bytes,
) -> dict[str, Any]:
    if not filename or not is_allowed_file(filename):
        raise HTTPException(status_code=400, detail="Please upload a JPG or PNG image.")

    if not file_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded image '{filename}' is empty.")

    upload_path = save_upload_bytes(file_bytes, UPLOADS_DIR, filename)

    try:
        original_image = read_image(upload_path)
    except ValueError as error:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error

    detection = detector.detect_leaf(original_image)
    leaf_crop, adjusted_bbox = crop_image(original_image, detection["bbox"])

    segmentation = segmenter.segment_leaf(leaf_crop)
    disease_mask = segmentation["mask"]

    severity_percentage, disease_pixels, total_pixels = calculate_severity(disease_mask)
    severity_level = classify_severity(severity_percentage)

    disease_prediction = classifier.predict(leaf_crop)
    if disease_prediction is None:
        disease_prediction = heuristic_predict_disease(leaf_crop, disease_mask, severity_percentage)

    leaf_green_ratio = calculate_leaf_green_ratio(leaf_crop)

    if should_override_to_healthy(disease_prediction, leaf_green_ratio):
        disease_prediction = build_healthy_prediction(disease_prediction)
        disease_mask = clear_disease_mask(disease_mask)
        severity_percentage, disease_pixels, total_pixels = calculate_severity(disease_mask)
        severity_level = "Healthy"

    disease_name = disease_prediction["disease"]
    disease_info = DISEASE_INFO.get(disease_name, DISEASE_INFO["Healthy"])

    segmented_visual = render_segmented_result(
        original_image=original_image,
        leaf_bbox=adjusted_bbox,
        disease_mask=disease_mask,
        disease_name=disease_name,
        severity_percentage=severity_percentage,
    )
    result_path = save_result_image(segmented_visual, RESULTS_DIR, upload_path.stem)

    confidence = round(
        (
            float(detection["confidence"])
            + float(segmentation["confidence"])
            + float(disease_prediction["confidence"])
        )
        / 3,
        2,
    )

    return {
        "uploaded_filename": filename,
        "disease": disease_name,
        "confidence": confidence,
        "severity_percentage": severity_percentage,
        "severity_level": severity_level,
        "precaution": disease_info["precaution"],
        "organic_remedy": disease_info["organic_remedy"],
        "chemical_remedy": disease_info["chemical_remedy"],
        "fertilizer_advice": disease_info["fertilizer_advice"],
        "segmented_image": str(request.url_for("results", path=result_path.name)),
        "original_image": str(request.url_for("uploads", path=upload_path.name)),
        "leaf_confidence": detection["confidence"],
        "segmentation_confidence": segmentation["confidence"],
        "prediction_source": disease_prediction.get("prediction_source", "heuristic_fallback"),
        "disease_pixels": disease_pixels,
        "total_pixels": total_pixels,
    }


DISEASE_INFO = load_disease_info()
detector = RTDETRDetector()
segmenter = Mask2FormerSegmenter()
classifier = TomatoDiseaseClassifier(DEFAULT_CHECKPOINT_PATH)

app = FastAPI(
    title="Tomato Leaf Disease Detection API",
    description="Detects tomato leaves, segments diseased regions, estimates severity, and suggests remedies.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


@app.get("/")
def read_root() -> dict[str, str]:
    return {
        "message": (
            "Tomato leaf disease API is running. "
            "Use POST /detect for one image or POST /detect-batch for one or more JPG/PNG images."
        )
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "detector_mode": "dummy" if detector.use_dummy else "real",
        "segmenter_mode": "dummy" if segmenter.use_dummy else "real",
        "classifier_mode": classifier.mode,
        "classifier_checkpoint": str(classifier.checkpoint_path),
        "classifier_load_error": classifier.load_error or "",
    }


@app.post("/detect")
async def detect_leaf(request: Request, image: UploadFile = File(...)) -> dict[str, object]:
    file_bytes = await image.read()
    return analyze_image_upload(
        request,
        filename=image.filename or "",
        file_bytes=file_bytes,
    )


@app.post("/detect-batch")
async def detect_leaf_batch(
    request: Request,
    images: list[UploadFile] = File(...),
) -> dict[str, object]:
    if not images:
        raise HTTPException(status_code=400, detail="Please upload at least one JPG or PNG image.")

    results: list[dict[str, Any]] = []

    for image in images:
        file_bytes = await image.read()
        results.append(
            analyze_image_upload(
                request,
                filename=image.filename or "",
                file_bytes=file_bytes,
            )
        )

    return {
        "count": len(results),
        "results": results,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
