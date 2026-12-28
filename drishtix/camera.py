"""DRISHTIX — OpenCV camera discovery and safe capture utilities."""

from __future__ import annotations

import platform
from typing import Any

import cv2
import numpy as np


def _open_capture(index: int) -> cv2.VideoCapture:
    """Open an OpenCV camera using DirectShow on Windows for reliability."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def detect_available_cameras(max_index: int = 4) -> list[dict[str, Any]]:
    """Probe camera indices 0..max_index-1 safely. Returns only working cameras."""
    cameras: list[dict[str, Any]] = []
    for idx in range(max_index):
        cap = None
        try:
            cap = _open_capture(idx)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    cameras.append(
                        {
                            "index": idx,
                            "label": f"Camera {idx} ({w}x{h})",
                            "width": int(w),
                            "height": int(h),
                        }
                    )
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return cameras


class CameraStream:
    """Managed OpenCV webcam wrapper with explicit error messages."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self.cap: cv2.VideoCapture | None = None
        self.is_open: bool = False
        self.last_error: str = ""

    def open(self) -> tuple[bool, str]:
        self.release()
        try:
            cap = _open_capture(self.camera_index)
            if not cap.isOpened():
                cap.release()
                self.last_error = (
                    f"Unable to open Camera {self.camera_index}. Check that a webcam is "
                    "connected, not used by another app, and camera permissions are enabled."
                )
                return False, self.last_error
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                self.last_error = (
                    f"Camera {self.camera_index} opened but returned no video frames."
                )
                return False, self.last_error
            self.cap = cap
            self.is_open = True
            self.last_error = ""
            return True, f"Camera {self.camera_index} active."
        except Exception as exc:
            self.last_error = f"Camera error: {exc}"
            return False, self.last_error

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_open or self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.last_error = "Lost frame from camera."
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.is_open = False
