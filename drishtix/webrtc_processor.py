"""DRISHTIX — Thread-safe WebRTC live video processor for browser webcam streaming."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from drishtix.model_engine import DrishtiXDetector, draw_detections

AV_AVAILABLE = False
WEBRTC_AVAILABLE = False
WEBRTC_IMPORT_ERROR = ""

av: Any = None
VideoProcessorBase: Any = object
RTCConfiguration: Any = None
webrtc_streamer: Any = None
WebRtcMode: Any = None

try:
    import av as _av

    av = _av
    AV_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    WEBRTC_IMPORT_ERROR = f"PyAV unavailable: {exc}"

try:
    from streamlit_webrtc import (
        RTCConfiguration as _RTCConfiguration,
        WebRtcMode as _WebRtcMode,
        webrtc_streamer as _webrtc_streamer,
    )

    RTCConfiguration = _RTCConfiguration
    WebRtcMode = _WebRtcMode
    webrtc_streamer = _webrtc_streamer
    WEBRTC_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    err = f"streamlit-webrtc unavailable: {exc}"
    WEBRTC_IMPORT_ERROR = f"{WEBRTC_IMPORT_ERROR}; {err}".strip("; ")


DEFAULT_RTC_CONFIG: dict[str, Any] = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
}


def get_rtc_configuration() -> tuple[dict[str, Any], bool]:
    """Build WebRTC ICE config using TURN credentials from Streamlit Secrets when available.

    Returns (rtc_config, using_turn). Never hardcodes private credentials.
    """
    ice_servers: list[dict[str, Any]] = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
    using_turn = False

    try:
        import streamlit as st

        if "webrtc" in st.secrets:
            sec = st.secrets["webrtc"]
            # Format A: explicit list of ICE server dicts under [webrtc].ice_servers
            if "ice_servers" in sec:
                custom = [dict(s) for s in sec["ice_servers"]]
                if custom:
                    ice_servers = custom
                    using_turn = any(
                        "turn:" in str(u).lower() or "turns:" in str(u).lower()
                        for s in custom
                        for u in (
                            s.get("urls", [])
                            if isinstance(s.get("urls"), list)
                            else [s.get("urls", "")]
                        )
                    )
            # Format B: single TURN server fields under [webrtc]
            elif "turn_url" in sec and "turn_username" in sec and "turn_password" in sec:
                turn_urls = sec["turn_url"]
                if isinstance(turn_urls, str):
                    turn_urls = [turn_urls]
                ice_servers.append(
                    {
                        "urls": list(turn_urls),
                        "username": str(sec["turn_username"]),
                        "credential": str(sec["turn_password"]),
                    }
                )
                using_turn = True
            # Format C: Metered.ca API credentials URL (e.g., https://<app>.metered.live/api/v1/turn/credentials?apiKey=...)
            elif "metered_credentials_url" in sec:
                import json
                from urllib.request import urlopen

                with urlopen(str(sec["metered_credentials_url"]), timeout=5) as resp:
                    fetched = json.loads(resp.read().decode("utf-8"))
                if isinstance(fetched, list) and fetched:
                    ice_servers = fetched
                    using_turn = True
    except Exception:
        pass

    return {"iceServers": ice_servers}, using_turn


class LiveDetectionState:
    """Thread-safe shared state between WebRTC frame worker and Streamlit UI."""

    def __init__(self, detector: DrishtiXDetector) -> None:
        self.detector = detector
        self._lock = threading.Lock()
        self.confidence_threshold: float = 0.45
        self.show_zone_guides: bool = True
        self.process_every_n: int = 2
        self._frame_count: int = 0
        self._last_detections: list[dict[str, Any]] = []
        self._last_people_count: int = 0
        self._last_inference_ms: float = 0.0
        self._last_error: str = ""
        self._last_update_ts: float = 0.0

    def update_config(
        self,
        confidence_threshold: float,
        show_zone_guides: bool,
        process_every_n: int = 2,
    ) -> None:
        with self._lock:
            self.confidence_threshold = confidence_threshold
            self.show_zone_guides = show_zone_guides
            self.process_every_n = max(1, process_every_n)

    def get_snapshot(self) -> tuple[list[dict[str, Any]], int, float, str, float]:
        with self._lock:
            return (
                list(self._last_detections),
                self._last_people_count,
                self._last_inference_ms,
                self._last_error,
                self._last_update_ts,
            )

    def process_frame(self, frame: Any) -> Any:
        """WebRTC video_frame_callback target: receives & returns av.VideoFrame."""
        if not AV_AVAILABLE or av is None:
            return frame

        img_bgr: np.ndarray = frame.to_ndarray(format="bgr24")

        with self._lock:
            conf = self.confidence_threshold
            show_guides = self.show_zone_guides
            every_n = self.process_every_n
            self._frame_count += 1
            should_run = (self._frame_count % every_n == 0) or (self._frame_count == 1)
            cached_dets = list(self._last_detections)

        if not self.detector.loaded:
            with self._lock:
                self._last_error = "Model is not loaded."
            return frame

        if should_run:
            result = self.detector.predict(
                frame_bgr=img_bgr,
                confidence_threshold=conf,
                show_zone_guides=show_guides,
            )
            with self._lock:
                if result.error:
                    self._last_error = result.error
                else:
                    self._last_detections = list(result.detections)
                    self._last_people_count = result.people_count
                    self._last_inference_ms = result.inference_ms
                    self._last_error = ""
                    self._last_update_ts = time.time()
            annotated = result.annotated_frame if result.annotated_frame is not None else img_bgr
        else:
            annotated = draw_detections(
                frame_bgr=img_bgr,
                detections=cached_dets,
                show_zone_guides=show_guides,
            )

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")
