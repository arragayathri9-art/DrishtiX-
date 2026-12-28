"""DRISHTIX — Core configuration, class labels, paths, and safety constants."""

from __future__ import annotations

from pathlib import Path

# Project root directory (parent of the `drishtix` package)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# App identity
APP_NAME = "DRISHTIX"
APP_SUBTITLE = "AI-Powered Visual Recognition & Voice Assistance System"
APP_VERSION = "1.0.0"

# Exact 10-class mapping (index 0 is reserved for SSD-Lite background class)
CLASS_NAMES: list[str] = [
    "Background",    # 0
    "Chair",         # 1
    "Keys",          # 2
    "Spectacles",    # 3
    "Person",        # 4
    "Tablet",        # 5
    "Wallet",        # 6
    "Book",          # 7
    "Bag",           # 8
    "Bottle",        # 9
    "Mobile Phone",  # 10
]

OBJECT_CLASSES: list[str] = CLASS_NAMES[1:]  # Exactly 10 foreground classes
NUM_CLASSES: int = len(CLASS_NAMES)          # 11 (background + 10 classes)

# Mapping from display class name to raw_images folder name
CLASS_TO_FOLDER: dict[str, str] = {
    "Chair": "chair",
    "Keys": "keys",
    "Spectacles": "spectacles",
    "Person": "person",
    "Tablet": "tablet",
    "Wallet": "wallet",
    "Book": "book",
    "Bag": "bag",
    "Bottle": "bottle",
    "Mobile Phone": "mobile_phone",
}

# Dataset reference metadata reported by project author
REPORTED_DATASET_IMAGES = 1338
REPORTED_DATASET_ANNOTATIONS = 2789

# Expected paths within the existing project structure
MODEL_DIR: Path = PROJECT_ROOT / "model"
MODEL_FILENAME = "drishtix_final_model.pth"
MODEL_SEARCH_PATHS: list[Path] = [
    MODEL_DIR / MODEL_FILENAME,
    PROJECT_ROOT / MODEL_FILENAME,
    PROJECT_ROOT / "models" / MODEL_FILENAME,
]

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_IMAGES_DIR: Path = DATASET_DIR / "raw_images"
ANNOTATIONS_DIR: Path = DATASET_DIR / "annotations"
PROCESSED_DIR: Path = DATASET_DIR / "processed"

# Runtime persistence (kept separate from dataset & model files)
DATA_DIR: Path = PROJECT_ROOT / "data"
DB_PATH: Path = DATA_DIR / "drishtix_history.db"
SETTINGS_PATH: Path = DATA_DIR / "settings.json"

# Default runtime settings
DEFAULT_SETTINGS: dict[str, object] = {
    "camera_index": 0,
    "confidence_threshold": 0.45,
    "voice_enabled": True,
    "voice_rate": 165,           # words per minute (typical range: 110–240)
    "voice_cooldown_sec": 6.0,   # minimum seconds before repeating unchanged scene
    "announce_people_count": True,
    "announce_positions": True,
    "show_zone_guides": True,
    "model_path_override": "",
    "input_device": "auto",      # "auto", "cuda", or "cpu"
    "history_log_interval_sec": 2.0,
}

# Spatial horizontal zone thresholds (fraction of frame width)
LEFT_ZONE_MAX = 1.0 / 3.0
CENTRE_ZONE_MAX = 2.0 / 3.0

# High-contrast, distinct BGR colors per class (for OpenCV overlays)
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Chair": (255, 191, 0),         # Deep sky blue
    "Keys": (0, 215, 255),          # Gold / amber
    "Spectacles": (255, 144, 30),   # Dodger blue
    "Person": (113, 204, 46),       # Emerald green
    "Tablet": (238, 130, 238),      # Violet
    "Wallet": (80, 127, 255),       # Coral
    "Book": (255, 255, 0),          # Cyan
    "Bag": (0, 165, 255),           # Orange
    "Bottle": (255, 204, 102),      # Soft azure
    "Mobile Phone": (180, 105, 255),# Rose
}

# Hex palette matching OpenCV colors (for Altair charts / UI badges)
CLASS_COLORS_HEX: dict[str, str] = {
    "Chair": "#38BDF8",
    "Keys": "#FBBF24",
    "Spectacles": "#60A5FA",
    "Person": "#34D399",
    "Tablet": "#C084FC",
    "Wallet": "#FB7185",
    "Book": "#22D3EE",
    "Bag": "#FB923C",
    "Bottle": "#818CF8",
    "Mobile Phone": "#F472B6",
}

# Mandatory safety notice
SAFETY_DISCLAIMER = (
    "DRISHTIX is an assistive research prototype developed as a BTech project. "
    "It is NOT a medical device and NOT a replacement for a white cane, guide dog, "
    "or trained mobility aid. It does not provide reliable distance measurement or "
    "guaranteed obstacle avoidance."
)
