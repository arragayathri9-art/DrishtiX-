"""DRISHTIX — Real PyTorch SSD-Lite MobileNetV3 Large inference engine.

Strictly honest: never generates fake or dummy detections when the model
checkpoint is missing, incompatible, or torchvision is unavailable.
"""

from __future__ import annotations

import time
from functools import partial
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from drishtix.config import (
    CENTRE_ZONE_MAX,
    CLASS_COLORS_BGR,
    CLASS_NAMES,
    LEFT_ZONE_MAX,
    NUM_CLASSES,
)

# Optional dependency probes (never crash dashboard import)
TORCH_AVAILABLE = False
TORCHVISION_AVAILABLE = False
TORCH_IMPORT_ERROR = ""
TORCHVISION_IMPORT_ERROR = ""

torch: Any = None
ssdlite320_mobilenet_v3_large: Any = None
SSDLiteClassificationHead: Any = None

try:
    import torch as _torch

    torch = _torch
    TORCH_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    TORCH_IMPORT_ERROR = str(exc)

try:
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large as _ssdlite320_mobilenet_v3_large,
    )
    from torchvision.models.detection.ssdlite import (
        SSDLiteClassificationHead as _SSDLiteClassificationHead,
    )

    ssdlite320_mobilenet_v3_large = _ssdlite320_mobilenet_v3_large
    SSDLiteClassificationHead = _SSDLiteClassificationHead
    TORCHVISION_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    TORCHVISION_IMPORT_ERROR = str(exc)


@dataclass
class EnvironmentInfo:
    """Snapshot of the active Python runtime's ML capabilities."""

    torch_available: bool
    torch_version: str
    torchvision_available: bool
    torchvision_version: str
    cuda_available: bool
    gpu_name: str
    error_detail: str = ""


def get_environment_info() -> EnvironmentInfo:
    """Inspect PyTorch, Torchvision, and CUDA availability."""
    torch_ver = (
        getattr(torch, "__version__", "Not installed")
        if TORCH_AVAILABLE
        else "Not installed"
    )
    tv_ver = "Not installed"

    if TORCHVISION_AVAILABLE:
        try:
            import torchvision

            tv_ver = getattr(torchvision, "__version__", "Installed")
        except Exception:
            tv_ver = "Installed"

    cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"

    errors = []
    if not TORCH_AVAILABLE:
        errors.append(f"PyTorch unavailable: {TORCH_IMPORT_ERROR}")
    if not TORCHVISION_AVAILABLE:
        errors.append(f"Torchvision unavailable: {TORCHVISION_IMPORT_ERROR}")

    return EnvironmentInfo(
        torch_available=TORCH_AVAILABLE,
        torch_version=torch_ver,
        torchvision_available=TORCHVISION_AVAILABLE,
        torchvision_version=tv_ver,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        error_detail="; ".join(errors),
    )


def classify_position(x1: float, x2: float, frame_width: int) -> str:
    """Map horizontal bounding-box center to LEFT, CENTRE, or RIGHT."""
    if frame_width <= 0:
        return "CENTRE"

    cx = (x1 + x2) / 2.0
    rel_x = cx / float(frame_width)

    if rel_x < LEFT_ZONE_MAX:
        return "LEFT"
    if rel_x <= CENTRE_ZONE_MAX:
        return "CENTRE"
    return "RIGHT"


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove `module.` prefix saved by torch.nn.DataParallel checkpoints."""
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        cleaned[new_key] = value
    return cleaned


def _extract_state_dict(
    checkpoint: Any,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Return (state_dict, nn_module) from common PyTorch checkpoint formats."""
    if isinstance(checkpoint, torch.nn.Module):
        return None, checkpoint

    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model", "net", "weights"):
            value = checkpoint.get(key)

            if isinstance(value, dict) and all(
                isinstance(k, str) for k in value.keys()
            ):
                return _strip_module_prefix(value), None

            if isinstance(value, torch.nn.Module):
                return None, value

        # Treat dictionary itself as raw state_dict if values are tensors.
        if checkpoint and all(isinstance(k, str) for k in checkpoint.keys()):
            if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                return _strip_module_prefix(checkpoint), None

    return None, None


@dataclass
class DetectionResult:
    """Result from running inference on a single frame."""

    detections: list[dict[str, Any]] = field(default_factory=list)
    people_count: int = 0
    inference_ms: float = 0.0
    annotated_frame: np.ndarray | None = None
    error: str = ""


class DrishtiXDetector:
    """Real SSD-Lite MobileNetV3 Large object detector wrapper."""

    def __init__(self) -> None:
        self.model: Any = None
        self.device: str = "cpu"
        self.model_path: Path | None = None
        self.loaded: bool = False
        self.status_message: str = "Model not loaded yet."
        self.checkpoint_warning: str = ""
        self.class_names: list[str] = list(CLASS_NAMES)
        self.load_time_ms: float = 0.0

    def _select_device(self, preferred: str = "auto") -> str:
        if not TORCH_AVAILABLE:
            return "cpu"

        pref = (preferred or "auto").lower()
        if pref == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if pref == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(
        self,
        model_path: str | Path,
        device_preference: str = "auto",
    ) -> tuple[bool, str]:
        """Load the trained `drishtix_final_model.pth` checkpoint."""
        self.loaded = False
        self.model = None
        self.checkpoint_warning = ""

        if not TORCH_AVAILABLE or not TORCHVISION_AVAILABLE:
            env = get_environment_info()
            self.status_message = (
                "PyTorch/Torchvision required for real inference are unavailable "
                f"in this Python environment ({env.error_detail})."
            )
            return False, self.status_message

        path = Path(model_path)
        if not path.is_file():
            self.status_message = (
                f"Trained checkpoint not found at: {path}. "
                "Place `drishtix_final_model.pth` inside the `model/` directory "
                "or specify its path in Settings."
            )
            return False, self.status_message

        t0 = time.perf_counter()
        target_device = self._select_device(device_preference)

        try:
            # Prefer weights_only=True for safety; fall back only if needed.
            try:
                checkpoint = torch.load(
                    path,
                    map_location=target_device,
                    weights_only=True,
                )
            except Exception as safe_exc:
                checkpoint = torch.load(
                    path,
                    map_location=target_device,
                    weights_only=False,
                )
                self.checkpoint_warning = (
                    "Loaded with weights_only=False because the checkpoint "
                    "contains pickled metadata/objects "
                    f"({type(safe_exc).__name__}). Only load trusted checkpoints."
                )

            state_dict, full_module = _extract_state_dict(checkpoint)

            if full_module is not None:
                model = full_module
                model.to(target_device)
                model.eval()

            elif state_dict is not None:
                # Recreate the exact SSD-Lite architecture used during training
                # without downloading unused pretrained weights (works offline).
                model: Any = ssdlite320_mobilenet_v3_large(
                    weights=None,
                    weights_backbone=None,
                )

                model.head.classification_head = SSDLiteClassificationHead(
                    in_channels=[672, 480, 512, 256, 256, 128],
                    num_anchors=[6, 6, 6, 6, 6, 6],
                    num_classes=NUM_CLASSES,
                    norm_layer=partial(
                        torch.nn.BatchNorm2d,
                        eps=0.001,
                        momentum=0.03,
                    ),
                )

                # Strict loading prevents silently accepting an incompatible model.
                try:
                    missing, unexpected = model.load_state_dict(
                        state_dict,
                        strict=True,
                    )
                    if missing or unexpected:
                        self.checkpoint_warning = (
                            f"Checkpoint loaded with missing={len(missing)}, "
                            f"unexpected={len(unexpected)} keys."
                        )
                except RuntimeError as shape_err:
                    self.status_message = (
                        "Checkpoint architecture or class count mismatch when "
                        f"loading into SSD-Lite MobileNetV3 Large "
                        f"(num_classes={NUM_CLASSES}, i.e., background + "
                        f"10 DrishtiX classes). Details: {shape_err}"
                    )
                    return False, self.status_message

                model.to(target_device)
                model.eval()

            else:
                self.status_message = (
                    "Unrecognized PyTorch checkpoint format. Expected a "
                    "state_dict or dictionary containing "
                    "'model_state_dict' / 'state_dict' / 'model'."
                )
                return False, self.status_message

            # Check embedded class labels, if the checkpoint contains them.
            if isinstance(checkpoint, dict):
                saved_classes = (
                    checkpoint.get("classes") or checkpoint.get("class_names")
                )

                if isinstance(saved_classes, (list, tuple)) and len(
                    saved_classes
                ) in (NUM_CLASSES, NUM_CLASSES - 1):
                    norm_saved = list(saved_classes)

                    if len(norm_saved) == NUM_CLASSES - 1:
                        norm_saved = ["Background"] + norm_saved

                    if [str(s).lower() for s in norm_saved] != [
                        c.lower() for c in CLASS_NAMES
                    ]:
                        self.checkpoint_warning += (
                            f" Note: checkpoint metadata lists classes "
                            f"{norm_saved}, while app config uses {CLASS_NAMES}."
                        )

            self.model = model
            self.device = target_device
            self.model_path = path
            self.loaded = True
            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            self.status_message = (
                f"Model loaded successfully on {self.device.upper()} "
                f"({self.load_time_ms:.0f} ms) from {path.name}."
            )
            return True, self.status_message

        except Exception as exc:
            self.status_message = f"Failed to load model checkpoint: {exc}"
            return False, self.status_message

    def unload(self) -> None:
        self.model = None
        self.loaded = False
        self.model_path = None
        self.status_message = "Model unloaded."

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        show_zone_guides: bool = True,
    ) -> DetectionResult:
        """Run actual SSD-Lite inference on a BGR OpenCV frame."""
        if not self.loaded or self.model is None:
            return DetectionResult(
                annotated_frame=(
                    frame_bgr.copy() if frame_bgr is not None else None
                ),
                error="Model is not loaded. Cannot run detection.",
            )

        if frame_bgr is None or frame_bgr.size == 0:
            return DetectionResult(error="Empty video frame received.")

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        tensor = (
            torch.from_numpy(frame_rgb)
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            .div(255.0)
            .to(self.device)
        )

        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                outputs = self.model([tensor])
        except Exception as exc:
            return DetectionResult(
                annotated_frame=frame_bgr.copy(),
                error=f"Inference error: {exc}",
            )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        output = outputs[0]

        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        detections: list[dict[str, Any]] = []
        people_count = 0

        for box, cls_id, score in zip(boxes, labels, scores):
            conf = float(score)
            if conf < confidence_threshold:
                continue

            cls_idx = int(cls_id)
            if cls_idx <= 0 or cls_idx >= len(self.class_names):
                continue

            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0.0, min(x1, width - 1))
            y1 = max(0.0, min(y1, height - 1))
            x2 = max(0.0, min(x2, width - 1))
            y2 = max(0.0, min(y2, height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            label = self.class_names[cls_idx]
            position = classify_position(x1, x2, width)

            if label == "Person":
                people_count += 1

            detections.append(
                {
                    "label": label,
                    "class_id": cls_idx,
                    "confidence": conf,
                    "position": position,
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "timestamp": timestamp,
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)

        annotated = draw_detections(
            frame_bgr=frame_bgr,
            detections=detections,
            show_zone_guides=show_zone_guides,
        )

        return DetectionResult(
            detections=detections,
            people_count=people_count,
            inference_ms=inference_ms,
            annotated_frame=annotated,
        )


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    show_zone_guides: bool = True,
) -> np.ndarray:
    """Render clean bounding boxes, labels, confidence, and LEFT/CENTRE/RIGHT zones."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    if show_zone_guides:
        overlay = canvas.copy()
        x_left = int(width * LEFT_ZONE_MAX)
        x_right = int(width * CENTRE_ZONE_MAX)
        guide_color = (148, 163, 184)

        # Subtle vertical dashed lines.
        step = 18
        for y in range(0, height, step * 2):
            cv2.line(
                overlay,
                (x_left, y),
                (x_left, min(y + step, height)),
                guide_color,
                1,
            )
            cv2.line(
                overlay,
                (x_right, y),
                (x_right, min(y + step, height)),
                guide_color,
                1,
            )

        cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

        # Subtle zone header tags.
        font = cv2.FONT_HERSHEY_SIMPLEX
        zones = (
            ("LEFT", x_left // 2),
            ("CENTRE", width // 2),
            ("RIGHT", (x_right + width) // 2),
        )

        for text, zone_x in zones:
            (text_width, text_height), _ = cv2.getTextSize(
                text,
                font,
                0.48,
                1,
            )
            px = max(
                8,
                min(zone_x - text_width // 2, width - text_width - 8),
            )
            cv2.rectangle(
                canvas,
                (px - 6, 8),
                (px + text_width + 6, 14 + text_height + 4),
                (15, 23, 42),
                -1,
            )
            cv2.putText(
                canvas,
                text,
                (px, 12 + text_height),
                font,
                0.48,
                (186, 230, 253),
                1,
                cv2.LINE_AA,
            )

    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        label = detection["label"]
        confidence_pct = detection["confidence"] * 100.0
        position = detection["position"]
        color = CLASS_COLORS_BGR.get(label, (255, 191, 0))

        # Bounding box with crisp corner accents.
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        corner_len = max(
            10,
            min(22, (x2 - x1) // 5, (y2 - y1) // 5),
        )
        thickness = 4

        cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), color, thickness)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), color, thickness)
        cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), color, thickness)
        cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), color, thickness)
        cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), color, thickness)
        cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), color, thickness)
        cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), color, thickness)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), color, thickness)

        # Label pill.
        caption = f"{label} {confidence_pct:.0f}% | {position}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        text_thickness = 1

        (text_width, text_height), baseline = cv2.getTextSize(
            caption,
            font,
            scale,
            text_thickness,
        )

        tag_y1 = max(0, y1 - text_height - baseline - 10)
        tag_y2 = tag_y1 + text_height + baseline + 10
        tag_x2 = min(width - 1, x1 + text_width + 12)

        cv2.rectangle(
            canvas,
            (x1, tag_y1),
            (tag_x2, tag_y2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            caption,
            (x1 + 6, tag_y2 - baseline - 4),
            font,
            scale,
            (10, 15, 28),
            2,
            cv2.LINE_AA,
        )

    return canvas
