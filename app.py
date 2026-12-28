"""DRISHTIX — AI-Powered Visual Recognition & Voice Assistance Dashboard.

Streamlit web dashboard integrated with the custom 10-class SSD-Lite
MobileNetV3 Large PyTorch object detection pipeline.
"""

from __future__ import annotations

import platform
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from drishtix.camera import CameraStream, detect_available_cameras
from drishtix.config import (
    APP_NAME,
    APP_VERSION,
    CLASS_NAMES,
    MODEL_DIR,
    MODEL_FILENAME,
    OBJECT_CLASSES,
    REPORTED_DATASET_ANNOTATIONS,
    REPORTED_DATASET_IMAGES,
)
from drishtix.dataset_info import (
    discover_model_path,
    list_sample_images,
    scan_annotations,
    scan_processed,
    scan_raw_dataset,
)
from drishtix.model_engine import DrishtiXDetector, get_environment_info
from drishtix.storage import (
    clear_history,
    fetch_history,
    fetch_summary_stats,
    init_db,
    load_settings,
    log_detections,
    save_settings,
)
from drishtix.ui_components import (
    build_object_count_chart,
    build_position_chart,
    build_timeline_chart,
    inject_theme,
    render_hero,
    render_html,
    render_kpi_card,
    render_page_header,
    render_safety_footer,
    render_sidebar_brand,
    speak_in_browser,
    status_pill,
)
from drishtix.voice import VoiceAnnouncer, compute_scene_signature, format_announcement
from drishtix.webrtc_processor import (
    WEBRTC_AVAILABLE,
    WEBRTC_IMPORT_ERROR,
    LiveDetectionState,
    WebRtcMode,
    get_rtc_configuration,
    webrtc_streamer,
)

# Page configuration (must be first Streamlit command)
st.set_page_config(
    page_title="DRISHTIX — Visual Assistance AI",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Home Dashboard",
    "Live Detection",
    "Voice Assistance",
    "Detection History",
    "Analytics",
    "Settings",
]


@st.cache_resource(show_spinner=False)
def get_detector() -> DrishtiXDetector:
    return DrishtiXDetector()


@st.cache_resource(show_spinner=False)
def get_announcer() -> VoiceAnnouncer:
    s = load_settings()
    return VoiceAnnouncer(
        rate=int(s["voice_rate"]),
        enabled=bool(s["voice_enabled"]),
        cooldown_sec=float(s["voice_cooldown_sec"]),
    )


def init_session_state() -> None:
    init_db()
    if "settings" not in st.session_state:
        st.session_state["settings"] = load_settings()
    if "camera_running" not in st.session_state:
        st.session_state["camera_running"] = False
    if "last_people_count" not in st.session_state:
        st.session_state["last_people_count"] = 0
    if "last_frame_detections" not in st.session_state:
        st.session_state["last_frame_detections"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:8]
    if "auto_load_attempted" not in st.session_state:
        st.session_state["auto_load_attempted"] = False
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]


def navigate_to(page: str) -> None:
    st.session_state["pending_nav"] = page
    st.rerun()


def ensure_model_auto_load(detector: DrishtiXDetector, settings: dict[str, Any]) -> None:
    """Attempt loading `drishtix_final_model.pth` once automatically if found."""
    if st.session_state.get("auto_load_attempted"):
        return
    st.session_state["auto_load_attempted"] = True
    model_path = discover_model_path(str(settings.get("model_path_override", "")))
    if model_path is not None:
        detector.load(model_path, device_preference=str(settings.get("input_device", "auto")))


def render_sidebar(detector: DrishtiXDetector, announcer: VoiceAnnouncer) -> str:
    with st.sidebar:
        render_sidebar_brand()

        # Apply deferred navigation before instantiating the radio widget
        if "pending_nav" in st.session_state:
            st.session_state["nav_page"] = st.session_state.pop("pending_nav")

        selected = st.radio(
            "Navigation",
            PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.72rem;font-weight:700;letter-spacing:0.08em;"
            "color:#64748B;text-transform:uppercase;margin-bottom:0.55rem;'>System Telemetry</div>",
            unsafe_allow_html=True,
        )

        env = get_environment_info()
        model_path = discover_model_path(str(st.session_state["settings"].get("model_path_override", "")))

        if detector.loaded:
            st.markdown(status_pill(f"Model Ready ({detector.device.upper()})", "ok"), unsafe_allow_html=True)
        elif not env.torchvision_available:
            st.markdown(status_pill("Torchvision Missing", "err"), unsafe_allow_html=True)
        elif model_path is None:
            st.markdown(status_pill("Model File Missing", "warn"), unsafe_allow_html=True)
        else:
            st.markdown(status_pill("Model Not Loaded", "warn"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        if st.session_state.get("camera_running"):
            st.markdown(status_pill("Webcam Streaming", "ok"), unsafe_allow_html=True)
        else:
            st.markdown(status_pill("Webcam Idle", "info"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        if not announcer.available:
            if st.session_state["settings"].get("voice_enabled"):
                st.markdown(status_pill("Browser Voice Ready", "ok"), unsafe_allow_html=True)
            else:
                st.markdown(status_pill("Voice Muted", "info"), unsafe_allow_html=True)
        elif st.session_state["settings"].get("voice_enabled"):
            st.markdown(status_pill("Voice Active", "ok"), unsafe_allow_html=True)
        else:
            st.markdown(status_pill("Voice Muted", "warn"), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(
            f"<div style='font-size:0.74rem;color:#64748B;line-height:1.5;'>"
            f"<b>{APP_NAME}</b> v{APP_VERSION}<br/>"
            f"Arch: SSD-Lite MobileNetV3 Large<br/>"
            f"Classes: {len(OBJECT_CLASSES)} custom objects<br/>"
            f"Runtime: {'CUDA ' + env.gpu_name if env.cuda_available else 'CPU'}"
            f"</div>",
            unsafe_allow_html=True,
        )
    return selected


# ---------------------------------------------------------------------------
# PAGE A: HOME DASHBOARD
# ---------------------------------------------------------------------------
def page_home(detector: DrishtiXDetector, announcer: VoiceAnnouncer) -> None:
    settings = st.session_state["settings"]
    env = get_environment_info()
    runtime_badge = f"CUDA • {env.gpu_name}" if env.cuda_available and detector.loaded else ("CPU MODE" if detector.loaded else "")
    render_hero(runtime_badge=runtime_badge)

    model_path = discover_model_path(str(settings.get("model_path_override", "")))
    stats = fetch_summary_stats()
    raw_info = scan_raw_dataset()
    ann_info = scan_annotations()
    proc_info = scan_processed()

    # Honest system status strip
    if detector.loaded:
        model_pill = status_pill(f"Loaded on {detector.device.upper()}", "ok")
    elif model_path is None:
        model_pill = status_pill("Awaiting drishtix_final_model.pth", "warn")
    elif not env.torchvision_available:
        model_pill = status_pill("Torchvision Not Installed", "err")
    else:
        model_pill = status_pill("Load Failed — Check Settings", "err")

    runtime_pill = (
        status_pill(f"PyTorch {env.torch_version} • CUDA Ready", "ok")
        if env.cuda_available and env.torchvision_available
        else status_pill(f"PyTorch {env.torch_version} • CPU", "warn" if env.torchvision_available else "err")
    )
    voice_pill = (
        status_pill("pyttsx3 Enabled", "ok")
        if announcer.available and settings["voice_enabled"]
        else status_pill("Voice Muted", "info")
        if announcer.available or not settings["voice_enabled"]
        else status_pill("Browser Voice Ready", "ok")
    )
    cam_pill = (
        status_pill("Camera Active", "ok")
        if st.session_state["camera_running"]
        else status_pill(f"Camera {settings['camera_index']} Standby", "info")
    )

    render_html(
        f"""
        <div class="dx-panel" style="display:flex;flex-wrap:wrap;align-items:center;
             justify-content:space-between;gap:0.75rem;">
          <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;
               color:#94A3B8;text-transform:uppercase;">System Status</div>
          <div style="display:flex;flex-wrap:wrap;gap:0.55rem;">
            {model_pill} {runtime_pill} {cam_pill} {voice_pill}
          </div>
        </div>
        """
    )

    # KPI Row (real logged data only — zero fake counts)
    latest = stats["latest"]
    latest_label = latest["object_name"] if latest else "None yet"
    latest_sub = (
        f"{latest['confidence']*100:.1f}% • {latest['position']} • {latest['timestamp']}"
        if latest
        else "Run Live Detection to log real predictions"
    )
    current_people = int(st.session_state.get("last_people_count", 0))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Objects Detected",
            f"{stats['total_detections']:,}",
            "Logged from real model inference",
            accent="#FFFFFF",
        )
    with c2:
        render_kpi_card(
            "People Count",
            str(current_people),
            f"{stats['people_detections']:,} total logged Person detections",
            accent="#22C55E",
        )
    with c3:
        render_kpi_card(
            "Latest Detection",
            latest_label,
            latest_sub,
            small_value=True,
            accent="#A1A1AA",
        )
    with c4:
        render_kpi_card(
            "Raw Dataset Images",
            f"{raw_info['total_images']:,}",
            f"10 classes found on disk (reported: {REPORTED_DATASET_IMAGES:,})",
            accent="#52525B",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Quick Actions
    qa1, qa2, qa3, qa4 = st.columns([1.2, 1.2, 1.2, 2.4])
    with qa1:
        if st.button("Open Live Detection", type="primary", width="stretch"):
            navigate_to("Live Detection")
    with qa2:
        if st.button("Voice Assistance", width="stretch"):
            navigate_to("Voice Assistance")
    with qa3:
        if st.button("Open Settings", width="stretch"):
            navigate_to("Settings")
    with qa4:
        if detector.loaded:
            m_name = detector.model_path.name if detector.model_path else MODEL_FILENAME
            render_html(
                f'<div class="dx-inline-status dx-inline-ok">'
                f'<span class="dx-dot dx-dot-ok"></span>'
                f'<span>Model active: <b>{m_name}</b> on <b>{detector.device.upper()}</b></span>'
                f'</div>'
            )
        elif model_path is None:
            render_html(
                f'<div class="dx-inline-status dx-inline-warn">'
                f'<span class="dx-dot dx-dot-warn"></span>'
                f'<span>Place <b>{MODEL_FILENAME}</b> inside <code>model/</code> to enable live predictions.</span>'
                f'</div>'
            )
        else:
            st.error(detector.status_message)

    # Honest missing-files setup card when applicable
    missing_items = []
    if model_path is None:
        missing_items.append(
            f"**Trained Model Missing:** `{MODEL_FILENAME}` was not found in `model/` or project root. "
            f"Copy your trained PyTorch checkpoint to `{MODEL_DIR / MODEL_FILENAME}`."
        )
    if not env.torchvision_available:
        missing_items.append(
            "**Torchvision Missing in Current Environment:** Live inference requires PyTorch + Torchvision. "
            "Run the dashboard from your project `.venv` (which has CUDA + Torchvision) after installing "
            "`streamlit pandas altair pyttsx3`."
        )
    if ann_info["file_count"] == 0:
        missing_items.append(
            f"**Annotations Folder Empty:** `dataset/annotations/` currently has 0 files "
            f"(your prompt notes {REPORTED_DATASET_ANNOTATIONS:,} annotations). Existing raw images in "
            "`dataset/raw_images/` are preserved untouched."
        )
    if proc_info["file_count"] == 0:
        missing_items.append(
            "**Processed Dataset Folder Empty:** `dataset/processed/` has 0 files. Not required for inference "
            "once `drishtix_final_model.pth` is placed in `model/`."
        )

    if missing_items:
        with st.expander(
            "Project Inspection Notes — Items Requiring Your Existing Files",
            expanded=(not detector.loaded),
        ):
            for item in missing_items:
                st.markdown(f"- {item}")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Two-column lower section: 10 classes + recent activity
    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        st.markdown("#### Custom 10-Class Detection Inventory")
        sub_l, sub_r = st.columns(2)
        for idx, cls_name in enumerate(OBJECT_CLASSES, start=1):
            cnt = raw_info["class_counts"].get(cls_name, 0)
            target_col = sub_l if idx <= 5 else sub_r
            with target_col:
                render_html(
                    f'<div class="dx-class-chip">'
                    f'<div><span class="dx-class-idx">#{idx:02d}</span>'
                    f'<span class="dx-class-name">{cls_name}</span></div>'
                    f'<span class="dx-class-count">{cnt} imgs</span>'
                    f'</div>'
                )

    with right_col:
        st.markdown("#### Recent Real Detections")
        recent = fetch_history(limit=7)
        if not recent:
            render_html(
                '<div class="dx-panel">'
                '<div class="dx-panel-title">No detections recorded yet</div>'
                '<div style="color:#94A3B8;font-size:0.86rem;line-height:1.5;">'
                'DRISHTIX never shows simulated or placeholder AI predictions. '
                'Once <code>drishtix_final_model.pth</code> is loaded and you run '
                '<b>Live Detection</b> (webcam or image test), every real detection '
                'will appear here with timestamp, confidence, and spatial zone.'
                '</div></div>'
            )
        else:
            df_recent = pd.DataFrame(recent)[["timestamp", "object_name", "confidence", "position"]]
            df_recent["confidence"] = (df_recent["confidence"] * 100.0).map(lambda v: f"{v:.1f}%")
            df_recent.columns = ["Timestamp", "Object", "Confidence", "Position"]
            st.dataframe(df_recent, hide_index=True, width="stretch")

    render_safety_footer()


# ---------------------------------------------------------------------------
# PAGE B: LIVE DETECTION
# ---------------------------------------------------------------------------
def _handle_detections(
    detections: list[dict[str, Any]],
    announcer: VoiceAnnouncer,
    settings: dict[str, Any],
    source: str,
    last_log_time_ref: list[float],
    force_log: bool = False,
) -> tuple[str, bool]:
    """Update session state, persist to SQLite (throttled), and trigger TTS."""
    people_count = sum(1 for d in detections if d["label"] == "Person")
    st.session_state["last_people_count"] = people_count
    st.session_state["last_frame_detections"] = detections

    now = time.time()
    log_interval = float(settings.get("history_log_interval_sec", 2.0))
    if detections and (force_log or (now - last_log_time_ref[0]) >= log_interval):
        log_detections(
            detections,
            source=source,
            session_id=st.session_state.get("session_id"),
        )
        last_log_time_ref[0] = now

    announcer.update_config(
        enabled=bool(settings.get("voice_enabled", True)),
        rate=int(settings.get("voice_rate", 165)),
        cooldown_sec=float(settings.get("voice_cooldown_sec", 6.0)),
    )
    queued, voice_status = announcer.announce_detections(
        detections=detections,
        announce_people_count=bool(settings.get("announce_people_count", True)),
        announce_positions=bool(settings.get("announce_positions", True)),
    )
    return voice_status, queued


def page_live_detection(detector: DrishtiXDetector, announcer: VoiceAnnouncer) -> None:
    render_page_header(
        "Live Detection",
        "Real-time SSD-Lite MobileNetV3 Large inference with bounding boxes, spatial zones (LEFT / CENTRE / RIGHT), and voice feedback.",
    )

    settings = st.session_state["settings"]
    env = get_environment_info()
    model_path = discover_model_path(str(settings.get("model_path_override", "")))

    # Status bar before tabs
    if not detector.loaded:
        if not env.torchvision_available:
            st.error(
                "Real inference cannot start because **Torchvision is not installed** in this Python runtime. "
                "Please run Streamlit from your project `.venv` (which has CUDA + Torchvision) — see README.md."
            )
        elif model_path is None:
            st.warning(
                f"**Trained model file missing:** `{MODEL_FILENAME}` was not found at `{MODEL_DIR / MODEL_FILENAME}`. "
                "Live detection is disabled until your actual trained PyTorch checkpoint is provided. "
                "No fake or dummy predictions are ever generated."
            )
        else:
            st.warning(f"Model found at `{model_path}` but not loaded: {detector.status_message}")
            if st.button("Load Model Now", type="primary"):
                ok, msg = detector.load(model_path, device_preference=str(settings.get("input_device", "auto")))
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    if detector.checkpoint_warning:
        st.info(detector.checkpoint_warning)

    has_local_cam = True if platform.system() != "Linux" else Path("/dev/video0").exists()
    if has_local_cam:
        tab_cam, tab_browser, tab_img = st.tabs(
            ["Live Webcam Feed", "Live Browser Video", "Test on Single Image"]
        )
    else:
        tab_browser, tab_img, tab_cam = st.tabs(
            ["Live Browser Video", "Test on Single Image", "Local Webcam (Desktop Only)"]
        )

    # ---- TAB 1: Live Webcam ----
    with tab_cam:
        if not has_local_cam:
            st.info(
                "This app is running on a **cloud server** with no physical webcam attached. "
                "Use the **Live Browser Video** tab for continuous real-time detection "
                "using your laptop or phone camera."
            )
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.0, 1.0, 1.4, 1.4])
        with ctrl1:
            start_disabled = (not detector.loaded) or st.session_state["camera_running"]
            if st.button("Start Webcam", type="primary", disabled=start_disabled, width="stretch"):
                st.session_state["camera_running"] = True
                st.session_state.pop("camera_error", None)
                st.rerun()
        with ctrl2:
            if st.button("Stop Webcam", disabled=not st.session_state["camera_running"], width="stretch"):
                st.session_state["camera_running"] = False
                st.session_state.pop("camera_error", None)
                st.rerun()
        with ctrl3:
            conf_live = st.slider(
                "Confidence Threshold",
                min_value=0.10,
                max_value=0.95,
                value=float(settings["confidence_threshold"]),
                step=0.05,
                key="live_conf_slider",
            )
            if conf_live != float(settings["confidence_threshold"]):
                settings["confidence_threshold"] = conf_live
                save_settings(settings)
        with ctrl4:
            voice_live = st.toggle(
                "Voice Announcements",
                value=bool(settings["voice_enabled"]),
                key="live_voice_toggle",
            )
            if voice_live != bool(settings["voice_enabled"]):
                settings["voice_enabled"] = voice_live
                announcer.update_config(enabled=voice_live)
                save_settings(settings)

        feed_col, side_col = st.columns([1.65, 1.0])
        frame_placeholder = feed_col.empty()
        telemetry_placeholder = side_col.empty()

        if st.session_state["camera_running"]:
            if not detector.loaded:
                st.session_state["camera_running"] = False
                st.error("Stopped: model is not loaded.")
            else:
                cam_idx = int(settings.get("camera_index", 0))
                stream = CameraStream(camera_index=cam_idx)
                ok, cam_msg = stream.open()
                if not ok:
                    st.session_state["camera_running"] = False
                    st.session_state["camera_error"] = (
                        f"{cam_msg} On a deployed cloud app, use the "
                        "**Live Browser Video** tab instead."
                    )
                    st.rerun()
                else:
                    last_log_ref = [0.0]
                    try:
                        while st.session_state.get("camera_running", False):
                            t_start = time.perf_counter()
                            ok_frame, frame_bgr = stream.read()
                            if not ok_frame or frame_bgr is None:
                                frame_placeholder.error(
                                    stream.last_error or "Unable to read frame from camera."
                                )
                                st.session_state["camera_running"] = False
                                break

                            result = detector.predict(
                                frame_bgr=frame_bgr,
                                confidence_threshold=float(settings["confidence_threshold"]),
                                show_zone_guides=bool(settings.get("show_zone_guides", True)),
                            )
                            if result.error:
                                frame_placeholder.error(result.error)
                                st.session_state["camera_running"] = False
                                break

                            voice_status, _ = _handle_detections(
                                detections=result.detections,
                                announcer=announcer,
                                settings=settings,
                                source="webcam",
                                last_log_time_ref=last_log_ref,
                            )

                            if result.annotated_frame is None:
                                frame_placeholder.error("Detector returned an empty frame.")
                                st.session_state["camera_running"] = False
                                break

                            annotated_rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
                            frame_placeholder.image(
                                annotated_rgb,
                                channels="RGB",
                                width="stretch",
                                caption=f"Live Camera {cam_idx} • {result.inference_ms:.1f} ms inference",
                            )

                            fps = 1.0 / max(1e-4, time.perf_counter() - t_start)
                            with telemetry_placeholder.container():
                                m1, m2 = st.columns(2)
                                m1.metric("Objects", len(result.detections))
                                m2.metric("People", result.people_count)
                                m3, m4 = st.columns(2)
                                m3.metric("Inference", f"{result.inference_ms:.0f} ms")
                                m4.metric("FPS", f"{fps:.1f}")

                                if result.detections:
                                    rows = [
                                        {
                                            "Object": d["label"],
                                            "Confidence": f"{d['confidence']*100:.1f}%",
                                            "Position": d["position"],
                                        }
                                        for d in result.detections
                                    ]
                                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                                else:
                                    st.info("No objects above confidence threshold in this frame.")

                                st.caption(f"Voice: {voice_status}")

                            time.sleep(0.015)
                    finally:
                        stream.release()
        else:
            if st.session_state.get("camera_error"):
                frame_placeholder.error(st.session_state["camera_error"])
            else:
                frame_placeholder.markdown(
                    '<div class="dx-panel" style="min-height:320px;display:flex;flex-direction:column;'
                    'align-items:center;justify-content:center;text-align:center;">'
                    '<div style="font-size:2.4rem;margin-bottom:0.4rem;">📷</div>'
                    '<div class="dx-panel-title" style="font-size:1.08rem;">Webcam Feed Standby</div>'
                    '<div style="color:#94A3B8;font-size:0.87rem;max-width:420px;line-height:1.5;">'
                    'Click <b>Start Webcam</b> once your trained model (<code>drishtix_final_model.pth</code>) '
                    'is loaded. Bounding boxes, confidence percentages, and LEFT / CENTRE / RIGHT '
                    'positions will stream live here.</div></div>',
                    unsafe_allow_html=True,
                )
            with telemetry_placeholder.container():
                render_html(
                    '<div class="dx-panel">'
                    '<div class="dx-panel-title">Live Spatial Zones</div>'
                    '<div style="color:#94A3B8;font-size:0.84rem;line-height:1.6;">'
                    '• <b>LEFT</b> — horizontal center in left third (0%–33%)<br/>'
                    '• <b>CENTRE</b> — horizontal center in middle third (33%–67%)<br/>'
                    '• <b>RIGHT</b> — horizontal center in right third (67%–100%)'
                    '</div></div>'
                )
                st.caption(
                    f"Active camera index: `{settings['camera_index']}` • "
                    f"Confidence threshold: `{settings['confidence_threshold']:.2f}`"
                )

    # ---- TAB 2: Real-Time Browser Video Stream (WebRTC — Cloud & Mobile) ----
    with tab_browser:
        if not WEBRTC_AVAILABLE or webrtc_streamer is None or WebRtcMode is None:
            st.error(
                "Real-time browser video streaming requires `streamlit-webrtc` and `av` "
                f"({WEBRTC_IMPORT_ERROR}). Install them with `pip install streamlit-webrtc av`."
            )
        elif not detector.loaded:
            st.warning(
                "Model is not loaded yet — real-time browser detection is disabled until "
                "`drishtix_final_model.pth` is available."
            )
        else:
            st.caption(
                "Continuous **real-time video detection** right in your browser (laptop or phone) "
                "using WebRTC — no need to take photos. Click **START** and allow camera access."
            )
            wc1, wc2, wc3 = st.columns([1.5, 1.3, 1.1])
            with wc1:
                webrtc_conf = st.slider(
                    "Confidence Threshold",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(settings["confidence_threshold"]),
                    step=0.05,
                    key="webrtc_conf_slider",
                )
                if webrtc_conf != float(settings["confidence_threshold"]):
                    settings["confidence_threshold"] = webrtc_conf
                    save_settings(settings)
            with wc2:
                default_skip = 1 if detector.device == "cuda" else 2
                skip_label = st.selectbox(
                    "Processing Rate",
                    options=[1, 2, 3],
                    index=[1, 2, 3].index(default_skip),
                    format_func=lambda n: "Every frame (best on GPU)" if n == 1 else f"Every {n} frames (smoother CPU)",
                    key="webrtc_frame_skip",
                )
            with wc3:
                webrtc_voice = st.toggle(
                    "Voice Alerts",
                    value=bool(settings["voice_enabled"]),
                    key="webrtc_voice_toggle",
                )
                if webrtc_voice != bool(settings["voice_enabled"]):
                    settings["voice_enabled"] = webrtc_voice
                    announcer.update_config(enabled=webrtc_voice)
                    save_settings(settings)

            if "webrtc_state" not in st.session_state:
                st.session_state["webrtc_state"] = LiveDetectionState(detector)
            webrtc_state: LiveDetectionState = st.session_state["webrtc_state"]
            webrtc_state.detector = detector
            webrtc_state.update_config(
                confidence_threshold=webrtc_conf,
                show_zone_guides=bool(settings.get("show_zone_guides", True)),
                process_every_n=skip_label,
            )

            rtc_config, using_turn = get_rtc_configuration()
            if not has_local_cam and not using_turn:
                st.info(
                    "Running on cloud without a **TURN relay server**. If the video gets stuck "
                    "on *Taking longer than usual* or stays black, add free TURN credentials under "
                    "**Manage app → Settings → Secrets** (see `README.md`)."
                )

            vid_col, tel_col = st.columns([1.65, 1.0])
            with vid_col:
                ctx = webrtc_streamer(
                    key="drishtix-live-webrtc",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=rtc_config,
                    video_frame_callback=webrtc_state.process_frame,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    video_html_attrs={
                        "autoPlay": True,
                        "controls": False,
                        "muted": True,
                        "playsInline": True,
                    },
                    async_processing=True,
                )

            with tel_col:
                is_playing = bool(ctx and ctx.state.playing)

                @st.fragment(run_every="2s" if is_playing else None)
                def _render_webrtc_telemetry() -> None:
                    dets, ppl, inf_ms, err, upd_ts = webrtc_state.get_snapshot()
                    if err:
                        st.error(err)

                    m1, m2 = st.columns(2)
                    m1.metric("Objects", len(dets))
                    m2.metric("People", ppl)
                    m3, m4 = st.columns(2)
                    m3.metric("Inference", f"{inf_ms:.0f} ms" if upd_ts > 0 else "—")
                    m4.metric("Device", detector.device.upper())

                    if not is_playing:
                        render_html(
                            '<div class="dx-panel">'
                            '<div class="dx-panel-title">Ready to Stream</div>'
                            '<div style="color:#A1A1AA;font-size:0.84rem;line-height:1.5;">'
                            'Press <b>START</b> under the video frame to begin live object '
                            'detection with <b>LEFT / CENTRE / RIGHT</b> zones.'
                            '</div></div>'
                        )
                        return

                    if dets:
                        rows = [
                            {
                                "Object": d["label"],
                                "Confidence": f"{d['confidence']*100:.1f}%",
                                "Position": d["position"],
                            }
                            for d in dets
                        ]
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

                        # Log real detections (throttled per update timestamp)
                        last_logged_ts = float(st.session_state.get("webrtc_last_logged_ts", 0.0))
                        log_interval = float(settings.get("history_log_interval_sec", 2.0))
                        if upd_ts > last_logged_ts and (upd_ts - last_logged_ts) >= log_interval:
                            st.session_state["webrtc_last_logged_ts"] = upd_ts
                            st.session_state["last_people_count"] = ppl
                            st.session_state["last_frame_detections"] = dets
                            log_detections(
                                dets,
                                source="webrtc-live",
                                session_id=st.session_state.get("session_id"),
                            )

                        # Voice alert with scene deduplication & cooldown
                        if webrtc_voice:
                            sig = compute_scene_signature(dets)
                            last_sig = st.session_state.get("webrtc_last_sig", ())
                            last_spoken_at = float(st.session_state.get("webrtc_last_spoken_at", 0.0))
                            cooldown = float(settings.get("voice_cooldown_sec", 6.0))
                            now = time.time()
                            if sig != last_sig or (now - last_spoken_at) >= cooldown:
                                spoken = format_announcement(
                                    dets,
                                    announce_people_count=bool(settings.get("announce_people_count", True)),
                                    announce_positions=bool(settings.get("announce_positions", True)),
                                )
                                st.session_state["webrtc_last_sig"] = sig
                                st.session_state["webrtc_last_spoken_at"] = now
                                if announcer.available:
                                    announcer.update_config(enabled=True, rate=int(settings.get("voice_rate", 165)))
                                    announcer.speak(spoken)
                                else:
                                    speak_in_browser(spoken, int(settings.get("voice_rate", 165)))
                                st.caption(f"Voice: {spoken}")
                    elif upd_ts > 0:
                        st.info("No objects above threshold in the latest frame.")
                    else:
                        st.caption("Waiting for first video frame…")

                _render_webrtc_telemetry()

    # ---- TAB 3: Single Image Inference ----
    with tab_img:
        st.markdown(
            "Upload a photo or pick a sample image from your existing `dataset/raw_images/` folder "
            "to run real inference with the loaded PyTorch checkpoint."
        )
        src_choice = st.radio(
            "Image Source",
            ["Upload Image", "Pick from dataset/raw_images/ (read-only)"],
            horizontal=True,
        )

        image_bgr: np.ndarray | None = None
        image_label = ""

        if src_choice == "Upload Image":
            uploaded = st.file_uploader("Upload JPG/PNG image", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if uploaded is not None:
                data = np.frombuffer(uploaded.read(), dtype=np.uint8)
                image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                image_label = uploaded.name
        else:
            chosen_cls = st.selectbox("Class Folder", OBJECT_CLASSES)
            samples = list_sample_images(class_label=chosen_cls, limit=25)
            if not samples:
                st.info(f"No images found for class `{chosen_cls}` in `dataset/raw_images/`.")
            else:
                sample_map = {p.name: p for p in samples}
                picked_name = st.selectbox("Select Image", list(sample_map.keys()))
                if picked_name:
                    p = sample_map[picked_name]
                    image_bgr = cv2.imread(str(p))
                    image_label = f"{chosen_cls}/{picked_name}"

        if image_bgr is not None:
            col_orig, col_res = st.columns(2)
            with col_orig:
                st.image(
                    cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Input Image: {image_label}",
                    width="stretch",
                )

            with col_res:
                if not detector.loaded:
                    st.info(
                        "Input image loaded, waiting for `drishtix_final_model.pth` to run real detection. "
                        "No fake predictions are displayed."
                    )
                else:
                    if st.button("Run Real Detection", type="primary", width="stretch"):
                        res = detector.predict(
                            frame_bgr=image_bgr,
                            confidence_threshold=float(settings["confidence_threshold"]),
                            show_zone_guides=bool(settings.get("show_zone_guides", True)),
                        )
                        if res.error:
                            st.error(res.error)
                        else:
                            v_msg, _ = _handle_detections(
                                detections=res.detections,
                                announcer=announcer,
                                settings=settings,
                                source=f"image:{image_label}",
                                last_log_time_ref=[0.0],
                                force_log=True,
                            )
                            if res.annotated_frame is not None:
                                st.image(
                                    cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB),
                                    caption=f"Detected {len(res.detections)} objects ({res.inference_ms:.1f} ms)",
                                    width="stretch",
                                )
                            if res.detections:
                                df = pd.DataFrame(
                                    [
                                        {
                                            "Object": d["label"],
                                            "Confidence": f"{d['confidence']*100:.1f}%",
                                            "Position": d["position"],
                                        }
                                        for d in res.detections
                                    ]
                                )
                                st.dataframe(df, hide_index=True, width="stretch")
                                if settings.get("voice_enabled") and not announcer.available:
                                    spoken = format_announcement(
                                        res.detections,
                                        announce_people_count=bool(settings.get("announce_people_count", True)),
                                        announce_positions=bool(settings.get("announce_positions", True)),
                                    )
                                    speak_in_browser(spoken, int(settings.get("voice_rate", 165)))
                                    v_msg = f"Browser speech: {spoken}"
                            else:
                                st.warning("No objects detected above current confidence threshold.")
                            st.caption(f"Voice status: {v_msg}")

    render_safety_footer()


# ---------------------------------------------------------------------------
# PAGE C: VOICE ASSISTANCE
# ---------------------------------------------------------------------------
def page_voice_assistance(announcer: VoiceAnnouncer) -> None:
    render_page_header(
        "Voice Assistance",
        "Control spoken guidance, people count announcements, speech speed, and duplicate-suppression cooldown.",
    )

    settings = st.session_state["settings"]

    if not announcer.available:
        st.info(
            "Offline `pyttsx3` is not available in this environment (expected on Linux/cloud hosts). "
            "Voice announcements automatically fall back to your **browser's Web Speech API**."
        )

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown("#### Speech Controls")
        enabled = st.toggle(
            "Enable Voice Announcements",
            value=bool(settings["voice_enabled"]),
        )
        announce_people = st.toggle(
            "Announce People Count",
            value=bool(settings["announce_people_count"]),
        )
        announce_pos = st.toggle(
            "Announce Object Positions (LEFT / CENTRE / RIGHT)",
            value=bool(settings["announce_positions"]),
        )
        rate = st.slider(
            "Voice Speed (Words per Minute)",
            min_value=110,
            max_value=240,
            value=int(settings["voice_rate"]),
            step=5,
        )
        cooldown = st.slider(
            "Repeat Suppression Cooldown (seconds)",
            min_value=2.0,
            max_value=20.0,
            value=float(settings["voice_cooldown_sec"]),
            step=1.0,
            help="Prevents repeatedly announcing the exact same unchanged scene.",
        )

        if st.button("Save Voice Preferences", type="primary"):
            settings.update(
                {
                    "voice_enabled": enabled,
                    "announce_people_count": announce_people,
                    "announce_positions": announce_pos,
                    "voice_rate": rate,
                    "voice_cooldown_sec": cooldown,
                }
            )
            save_settings(settings)
            announcer.update_config(enabled=enabled, rate=rate, cooldown_sec=cooldown)
            st.success("Voice preferences saved.")

    with c2:
        st.markdown("#### Voice Engine Test & Preview")
        custom_phrase = st.text_input(
            "Custom Test Phrase",
            value="DrishtiX voice assistance is ready.",
        )
        t1, t2 = st.columns(2)
        with t1:
            if st.button("Test Speech Output", width="stretch"):
                if announcer.available:
                    announcer.update_config(rate=rate)
                    ok, msg = announcer.speak(custom_phrase, force=True)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
                else:
                    speak_in_browser(custom_phrase, rate)
                    st.success(f"Sent to browser speech: {custom_phrase}")
        with t2:
            if st.button("Reset Deduplication", width="stretch"):
                announcer.reset_dedup()
                st.info("Next unchanged scene will be announced fresh.")

        st.markdown("#### Announcement Format Preview")
        last_dets = st.session_state.get("last_frame_detections", [])
        if last_dets:
            preview = format_announcement(last_dets, announce_people, announce_pos)
            st.info(f"Last real detection phrase: \"{preview}\"")
        else:
            st.caption(
                "Example phrasing format: *\"1 person detected in the centre. Chair on the left. Bottle on the right.\"* "
                "(No live detections have occurred yet.)"
            )

        if announcer.last_error:
            st.warning(announcer.last_error)

    st.markdown("#### Recent Spoken Announcements (This Session)")
    recent_log = announcer.recent_log
    if not recent_log:
        st.caption("No voice announcements triggered in this session yet.")
    else:
        df_log = pd.DataFrame(recent_log, columns=["Time", "Announcement"])
        st.dataframe(df_log, hide_index=True, width="stretch")

    render_safety_footer()


# ---------------------------------------------------------------------------
# PAGE D: DETECTION HISTORY
# ---------------------------------------------------------------------------
def page_history() -> None:
    render_page_header(
        "Detection History",
        "Searchable SQLite log of real object detections with timestamps, confidence scores, and spatial positions.",
    )

    f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.0, 0.8])
    with f1:
        obj_filter = st.multiselect("Filter by Object", OBJECT_CLASSES, default=[])
    with f2:
        pos_filter = st.multiselect("Filter by Position", ["LEFT", "CENTRE", "RIGHT"], default=[])
    with f3:
        min_conf_pct = st.slider("Min Confidence (%)", 0, 100, 0, step=5)
    with f4:
        limit = st.selectbox("Max Rows", [100, 250, 500, 1000], index=1)

    rows = fetch_history(
        limit=limit,
        object_filter=obj_filter or None,
        position_filter=pos_filter or None,
        min_confidence=min_conf_pct / 100.0,
    )

    if not rows:
        render_html(
            '<div class="dx-panel">'
            '<div class="dx-panel-title">Detection history is empty</div>'
            '<div style="color:#94A3B8;font-size:0.88rem;">'
            'No matching real detections are stored in <code>data/drishtix_history.db</code>. '
            'Run <b>Live Detection</b> with your trained model to record timestamps, labels, '
            'confidence scores, and positions.</div></div>'
        )
    else:
        df = pd.DataFrame(rows)
        display_df = pd.DataFrame(
            {
                "Timestamp": df["timestamp"],
                "Object": df["object_name"],
                "Confidence (%)": (df["confidence"] * 100.0).round(1),
                "Position": df["position"],
                "Source": df["source"],
            }
        )
        st.dataframe(display_df, hide_index=True, width="stretch")

        c_exp, c_clr = st.columns([1.2, 1.2])
        with c_exp:
            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export History as CSV",
                data=csv_bytes,
                file_name=f"drishtix_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with c_clr:
            if st.button("Clear Detection History", width="stretch"):
                removed = clear_history()
                st.success(f"Removed {removed} history record(s).")
                st.rerun()

    render_safety_footer()


# ---------------------------------------------------------------------------
# PAGE E: ANALYTICS
# ---------------------------------------------------------------------------
def page_analytics() -> None:
    render_page_header(
        "Analytics",
        "Real detection metrics, object frequency breakdown, spatial zone distribution, and read-only raw dataset inventory.",
    )

    stats = fetch_summary_stats()
    raw_info = scan_raw_dataset()

    tab_live, tab_dataset = st.tabs(["Detection Analytics (Real Inference)", "Dataset Inventory (Read-Only)"])

    with tab_live:
        k1, k2, k3, k4 = st.columns(4)
        top_obj = stats["by_object"][0]["object_name"] if stats["by_object"] else "—"
        top_cnt = f"{stats['by_object'][0]['count']} detections" if stats["by_object"] else "No data yet"

        with k1:
            render_kpi_card("Total Detections", f"{stats['total_detections']:,}", "SQLite logged detections")
        with k2:
            render_kpi_card("People Detections", f"{stats['people_detections']:,}", "Class: Person")
        with k3:
            render_kpi_card(
                "Avg Confidence",
                f"{stats['avg_confidence']*100:.1f}%" if stats["total_detections"] else "—",
                "Across logged detections",
            )
        with k4:
            render_kpi_card("Most Frequent", top_obj, top_cnt, small_value=True)

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        if stats["total_detections"] == 0:
            render_html(
                '<div class="dx-panel">'
                '<div class="dx-panel-title">Waiting for real detection data</div>'
                '<div style="color:#94A3B8;font-size:0.88rem;line-height:1.5;">'
                'Charts in this tab reflect only real predictions produced by '
                '<code>drishtix_final_model.pth</code>. You can still inspect your real '
                'on-disk raw image distribution right now in the <b>Dataset Inventory (Read-Only)</b> tab.'
                '</div></div>'
            )
        else:
            ch1, ch2 = st.columns([1.35, 1.0])
            with ch1:
                st.markdown("#### Object-Wise Detection Counts")
                st.altair_chart(build_object_count_chart(stats["by_object"]), width="stretch")
            with ch2:
                st.markdown("#### Spatial Zone Distribution")
                st.altair_chart(build_position_chart(stats["by_position"]), width="stretch")

            if stats["by_time"]:
                st.markdown("#### Detection Volume Over Time")
                st.altair_chart(build_timeline_chart(stats["by_time"]), width="stretch")

            st.markdown("#### Top Detected Objects Summary")
            df_top = pd.DataFrame(stats["by_object"])
            df_top["avg_confidence"] = (df_top["avg_confidence"] * 100.0).round(1)
            df_top.columns = ["Object Class", "Total Count", "Avg Confidence (%)"]
            st.dataframe(df_top, hide_index=True, width="stretch")

    with tab_dataset:
        st.markdown(
            f"Read-only scan of `dataset/raw_images/` (never modifies or deletes files). "
            f"Found **{raw_info['total_images']:,} image files** across 10 folders. "
            f"*(Project brief references {REPORTED_DATASET_IMAGES:,} images and "
            f"{REPORTED_DATASET_ANNOTATIONS:,} annotations — the annotation files are not currently in `dataset/annotations/`.)*"
        )
        if raw_info["exists"] and raw_info["total_images"] > 0:
            ds_rows = [
                {"object_name": cls, "count": cnt}
                for cls, cnt in sorted(raw_info["class_counts"].items(), key=lambda kv: kv[1], reverse=True)
            ]
            c_chart, c_tbl = st.columns([1.4, 1.0])
            with c_chart:
                st.altair_chart(build_object_count_chart(ds_rows), width="stretch")
            with c_tbl:
                df_ds = pd.DataFrame(ds_rows)
                df_ds["share_%"] = (df_ds["count"] / raw_info["total_images"] * 100.0).round(1)
                df_ds.columns = ["Class Folder", "Images", "Share (%)"]
                st.dataframe(df_ds, hide_index=True, width="stretch")
                ext_summary = ", ".join(f"`{k}`: {v}" for k, v in sorted(raw_info["extensions"].items()))
                st.caption(f"File types on disk: {ext_summary}")
        else:
            st.warning("`dataset/raw_images/` was not found or contains no image files.")

    render_safety_footer()


# ---------------------------------------------------------------------------
# PAGE F: SETTINGS
# ---------------------------------------------------------------------------
def page_settings(detector: DrishtiXDetector, announcer: VoiceAnnouncer) -> None:
    render_page_header(
        "Settings",
        "Configure camera device, detection threshold, voice settings, compute device, and model checkpoint path.",
    )

    settings = st.session_state["settings"]
    env = get_environment_info()

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Camera & Detection")
        if st.button("Scan Connected Cameras"):
            cams = detect_available_cameras(max_index=4)
            st.session_state["detected_cameras"] = cams
            if cams:
                st.success(f"Detected {len(cams)} working camera(s).")
            else:
                st.warning("No accessible webcams detected.")

        detected_cams = st.session_state.get("detected_cameras", [])
        if detected_cams:
            cam_options = {c["index"]: c["label"] for c in detected_cams}
            default_idx = int(settings["camera_index"])
            if default_idx not in cam_options:
                default_idx = detected_cams[0]["index"]
            camera_index = st.selectbox(
                "Select Camera",
                options=list(cam_options.keys()),
                index=list(cam_options.keys()).index(default_idx),
                format_func=lambda idx: cam_options[idx],
            )
        else:
            camera_index = st.number_input(
                "Camera Index",
                min_value=0,
                max_value=10,
                value=int(settings["camera_index"]),
                step=1,
            )

        conf_threshold = st.slider(
            "Default Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(settings["confidence_threshold"]),
            step=0.05,
        )
        show_guides = st.toggle(
            "Show LEFT / CENTRE / RIGHT Guide Overlay",
            value=bool(settings.get("show_zone_guides", True)),
        )
        log_interval = st.slider(
            "History Logging Interval (seconds)",
            min_value=0.5,
            max_value=10.0,
            value=float(settings.get("history_log_interval_sec", 2.0)),
            step=0.5,
        )

    with col_b:
        st.markdown("#### Voice Assistance")
        voice_enabled = st.toggle("Enable Voice Assistance", value=bool(settings["voice_enabled"]))
        voice_rate = st.slider(
            "Voice Speed (WPM)",
            min_value=110,
            max_value=240,
            value=int(settings["voice_rate"]),
            step=5,
        )
        voice_cooldown = st.slider(
            "Voice Deduplication Cooldown (s)",
            min_value=2.0,
            max_value=20.0,
            value=float(settings["voice_cooldown_sec"]),
            step=1.0,
        )

        st.markdown("#### PyTorch Model & Compute")
        model_override = st.text_input(
            "Custom Model Checkpoint Path (optional)",
            value=str(settings.get("model_path_override", "")),
            placeholder=str(MODEL_DIR / MODEL_FILENAME),
        )
        dev_choices = ["auto", "cuda", "cpu"]
        cur_dev = str(settings.get("input_device", "auto"))
        input_device = st.selectbox(
            "Inference Device",
            options=dev_choices,
            index=dev_choices.index(cur_dev) if cur_dev in dev_choices else 0,
        )

    b1, b2 = st.columns([1.2, 1.2])
    with b1:
        if st.button("Save All Settings", type="primary", width="stretch"):
            settings.update(
                {
                    "camera_index": camera_index if camera_index is not None else int(settings["camera_index"]),
                    "confidence_threshold": conf_threshold,
                    "show_zone_guides": show_guides,
                    "history_log_interval_sec": log_interval,
                    "voice_enabled": voice_enabled,
                    "voice_rate": voice_rate,
                    "voice_cooldown_sec": voice_cooldown,
                    "model_path_override": model_override.strip(),
                    "input_device": input_device,
                }
            )
            save_settings(settings)
            announcer.update_config(
                enabled=voice_enabled,
                rate=voice_rate,
                cooldown_sec=voice_cooldown,
            )
            st.success("Settings saved to `data/settings.json`.")
    with b2:
        if st.button("Load / Reload Model Checkpoint", width="stretch"):
            target = discover_model_path(model_override.strip())
            if target is None:
                st.error(
                    f"Could not find `{MODEL_FILENAME}` in `model/`, project root, or the custom path provided."
                )
            else:
                ok, msg = detector.load(target, device_preference=input_device)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    st.markdown("#### Environment Diagnostics")
    diag_df = pd.DataFrame(
        [
            {"Component": "PyTorch", "Status": env.torch_version},
            {"Component": "Torchvision", "Status": env.torchvision_version},
            {"Component": "CUDA GPU", "Status": f"Available ({env.gpu_name})" if env.cuda_available else "Not available (CPU mode)"},
            {"Component": "OpenCV", "Status": cv2.__version__},
            {"Component": "pyttsx3 TTS", "Status": "Available" if announcer.available else "Not installed"},
            {"Component": "Model Expected Path", "Status": str(MODEL_DIR / MODEL_FILENAME)},
            {"Component": "Loaded Model", "Status": str(detector.model_path) if detector.loaded else "None"},
            {"Component": "Class Count", "Status": f"{len(CLASS_NAMES)} (Background + {len(OBJECT_CLASSES)} classes)"},
        ]
    )
    st.dataframe(diag_df, hide_index=True, width="stretch")

    render_safety_footer()


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
def main() -> None:
    inject_theme()
    init_session_state()

    detector = get_detector()
    announcer = get_announcer()
    ensure_model_auto_load(detector, st.session_state["settings"])

    page = render_sidebar(detector, announcer)

    if page == "Home Dashboard":
        page_home(detector, announcer)
    elif page == "Live Detection":
        page_live_detection(detector, announcer)
    elif page == "Voice Assistance":
        page_voice_assistance(announcer)
    elif page == "Detection History":
        page_history()
    elif page == "Analytics":
        page_analytics()
    elif page == "Settings":
        page_settings(detector, announcer)


if __name__ == "__main__":
    main()
