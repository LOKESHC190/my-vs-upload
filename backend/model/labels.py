from __future__ import annotations

from pathlib import Path

FOLDER_TO_DISPLAY_NAME = {
    "Tomato_Bacterial_spot": "Bacterial Spot",
    "Tomato_Early_blight": "Early Blight",
    "Tomato_healthy": "Healthy",
    "Tomato_Late_blight": "Late Blight",
    "Tomato_Leaf_Mold": "Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider Mites (Two-Spotted Spider Mite)",
    "Tomato__Target_Spot": "Target Spot",
    "Tomato__Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato Yellow Leaf Curl Virus",
}

DEFAULT_CLASS_ORDER = list(FOLDER_TO_DISPLAY_NAME.keys())
DISPLAY_TO_FOLDER_NAME = {display: folder for folder, display in FOLDER_TO_DISPLAY_NAME.items()}


def folder_label_to_display_name(folder_label: str) -> str:
    return FOLDER_TO_DISPLAY_NAME.get(folder_label, folder_label.replace("_", " ").strip())


def get_dataset_class_dirs(dataset_root: Path) -> list[Path]:
    return [
        dataset_root / folder_name
        for folder_name in DEFAULT_CLASS_ORDER
        if (dataset_root / folder_name).is_dir()
    ]
