"""DRISHTIX — Read-only inspector for existing dataset folders and model files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from drishtix.config import (
    ANNOTATIONS_DIR,
    CLASS_TO_FOLDER,
    MODEL_SEARCH_PATHS,
    OBJECT_CLASSES,
    PROCESSED_DIR,
    RAW_IMAGES_DIR,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_raw_dataset() -> dict[str, Any]:
    """Read-only scan of dataset/raw_images/. Never modifies any files."""
    if not RAW_IMAGES_DIR.exists():
        return {
            "exists": False,
            "path": str(RAW_IMAGES_DIR),
            "total_images": 0,
            "class_counts": {},
            "extensions": {},
        }

    class_counts: dict[str, int] = {}
    extensions: dict[str, int] = {}
    total = 0

    for label in OBJECT_CLASSES:
        folder_name = CLASS_TO_FOLDER[label]
        folder = RAW_IMAGES_DIR / folder_name
        count = 0
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    count += 1
                    ext = p.suffix.lower()
                    extensions[ext] = extensions.get(ext, 0) + 1
        class_counts[label] = count
        total += count

    return {
        "exists": True,
        "path": str(RAW_IMAGES_DIR),
        "total_images": total,
        "class_counts": class_counts,
        "extensions": extensions,
    }


def list_sample_images(class_label: str | None = None, limit: int = 12) -> list[Path]:
    """Return a few sample raw image paths for read-only inspection."""
    if not RAW_IMAGES_DIR.exists():
        return []
    targets = (
        [RAW_IMAGES_DIR / CLASS_TO_FOLDER[class_label]]
        if class_label and class_label in CLASS_TO_FOLDER
        else [RAW_IMAGES_DIR / CLASS_TO_FOLDER[c] for c in OBJECT_CLASSES]
    )
    results: list[Path] = []
    for folder in targets:
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                results.append(p)
                if len(results) >= limit:
                    return results
    return results


def scan_annotations() -> dict[str, Any]:
    """Check whether annotation files exist in dataset/annotations/."""
    if not ANNOTATIONS_DIR.exists():
        return {"exists": False, "file_count": 0, "path": str(ANNOTATIONS_DIR)}
    files = [p for p in ANNOTATIONS_DIR.rglob("*") if p.is_file()]
    return {
        "exists": True,
        "file_count": len(files),
        "path": str(ANNOTATIONS_DIR),
        "sample_files": [p.name for p in files[:5]],
    }


def scan_processed() -> dict[str, Any]:
    """Check whether processed dataset files exist in dataset/processed/."""
    if not PROCESSED_DIR.exists():
        return {"exists": False, "file_count": 0, "path": str(PROCESSED_DIR)}
    files = [p for p in PROCESSED_DIR.rglob("*") if p.is_file()]
    return {
        "exists": True,
        "file_count": len(files),
        "path": str(PROCESSED_DIR),
    }


def discover_model_path(override: str = "") -> Path | None:
    """Locate `drishtix_final_model.pth` without inventing missing files."""
    if override and override.strip():
        candidate = Path(override.strip()).expanduser()
        if candidate.is_file():
            return candidate
    for path in MODEL_SEARCH_PATHS:
        if path.is_file():
            return path
    # Also scan `model/` for any .pth checkpoint just in case of a renamed file
    model_dir = MODEL_SEARCH_PATHS[0].parent
    if model_dir.is_dir():
        pth_files = sorted(model_dir.glob("*.pth"))
        if pth_files:
            return pth_files[0]
    return None
