"""DRISHTIX — Thread-safe text-to-speech engine with smart deduplication."""

from __future__ import annotations

import platform
import queue
import threading
import time
from collections import Counter
from typing import Any

PYTTSX3_AVAILABLE = False
PYTTSX3_IMPORT_ERROR = ""

try:
    import pyttsx3

    PYTTSX3_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    pyttsx3 = None  # type: ignore[assignment]
    PYTTSX3_IMPORT_ERROR = str(exc)


def format_announcement(
    detections: list[dict[str, Any]],
    announce_people_count: bool = True,
    announce_positions: bool = True,
) -> str:
    """Convert structured detections into clear, concise spoken guidance."""
    if not detections:
        return ""

    phrases: list[str] = []
    people = [d for d in detections if d["label"] == "Person"]
    if announce_people_count and people:
        if len(people) == 1:
            if announce_positions:
                pos_text = people[0]["position"].lower()
                phrases.append(f"1 person detected { _pos_phrase(pos_text) }.")
            else:
                phrases.append("1 person detected.")
        else:
            pos_list = ", ".join(d["position"].lower() for d in people[:3])
            if announce_positions:
                phrases.append(f"{len(people)} people detected at {pos_list}.")
            else:
                phrases.append(f"{len(people)} people detected.")

    others = [d for d in detections if d["label"] != "Person"]
    if announce_positions:
        # Group identical (label, position) so phrasing stays crisp
        pair_counts = Counter((d["label"], d["position"]) for d in others)
        for (label, pos), count in list(pair_counts.items())[:5]:
            pos_phrase = _pos_phrase(pos.lower())
            if count == 1:
                phrases.append(f"{label} {pos_phrase}.")
            else:
                phrases.append(f"{count} {label}s {pos_phrase}.")
    else:
        obj_counts = Counter(d["label"] for d in others)
        for label, count in list(obj_counts.items())[:5]:
            if count == 1:
                phrases.append(f"{label} detected.")
            else:
                phrases.append(f"{count} {label}s detected.")

    return " ".join(phrases)


def _pos_phrase(position_lower: str) -> str:
    if position_lower == "left":
        return "on the left"
    if position_lower == "right":
        return "on the right"
    return "in the centre"


def compute_scene_signature(detections: list[dict[str, Any]]) -> tuple[tuple[str, str, int], ...]:
    """Create a canonical scene signature to prevent repeating unchanged detections."""
    counts = Counter((str(d["label"]), str(d["position"])) for d in detections)
    return tuple(sorted((label, pos, cnt) for (label, pos), cnt in counts.items()))


class VoiceAnnouncer:
    """Asynchronous TTS announcer with stale-message dropping and deduplication."""

    def __init__(self, rate: int = 165, enabled: bool = True, cooldown_sec: float = 6.0) -> None:
        self.rate = rate
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec

        self._last_signature: tuple[tuple[str, str, int], ...] = ()
        self._last_announced_at: float = 0.0
        self._last_text: str = ""
        self._last_error: str = ""
        self._history: list[tuple[str, str]] = []  # (time_str, message)

        # Single-slot queue so live speech stays current and never builds backlog
        self._queue: queue.Queue[tuple[str, int]] = queue.Queue(maxsize=1)
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return PYTTSX3_AVAILABLE

    @property
    def last_text(self) -> str:
        with self._lock:
            return self._last_text

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def recent_log(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._history)

    def update_config(
        self,
        enabled: bool | None = None,
        rate: int | None = None,
        cooldown_sec: float | None = None,
    ) -> None:
        if enabled is not None:
            self.enabled = enabled
        if rate is not None:
            self.rate = max(100, min(260, rate))
        if cooldown_sec is not None:
            self.cooldown_sec = max(1.0, cooldown_sec)

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, daemon=True, name="drishtix-tts")
        self._worker.start()

    def _run_loop(self) -> None:
        is_windows = platform.system() == "Windows"
        com_initialized = False
        if is_windows:
            try:
                import pythoncom  # type: ignore[import-not-found]

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

        try:
            while True:
                text, rate = self._queue.get()
                if not text or not PYTTSX3_AVAILABLE or pyttsx3 is None:
                    continue
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", rate)
                    engine.say(text)
                    engine.runAndWait()
                    engine.stop()
                    del engine
                    with self._lock:
                        self._last_error = ""
                except Exception as exc:
                    with self._lock:
                        self._last_error = f"TTS playback error: {exc}"
        finally:
            if com_initialized:
                try:
                    import pythoncom  # type: ignore[import-not-found]

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def speak(self, text: str, force: bool = False) -> tuple[bool, str]:
        """Queue text for asynchronous speech. Returns (queued, status_message)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return False, "Nothing to announce."
        if not self.enabled and not force:
            return False, "Voice assistance is disabled."
        if not PYTTSX3_AVAILABLE:
            msg = f"pyttsx3 not installed ({PYTTSX3_IMPORT_ERROR})."
            with self._lock:
                self._last_error = msg
            return False, msg

        self._ensure_worker()

        # Replace any stale queued utterance with the newest one
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait((cleaned, self.rate))
        except queue.Full:
            return False, "Voice queue busy."

        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._last_text = cleaned
            self._last_announced_at = time.time()
            self._history.insert(0, (ts, cleaned))
            self._history = self._history[:25]
        return True, f"Announced: {cleaned}"

    def announce_detections(
        self,
        detections: list[dict[str, Any]],
        announce_people_count: bool = True,
        announce_positions: bool = True,
        force: bool = False,
    ) -> tuple[bool, str]:
        """Speak detections only when the scene changes or cooldown elapses."""
        if not self.enabled and not force:
            return False, "Voice assistance is disabled."
        if not detections:
            self._last_signature = ()
            return False, "No objects detected."

        sig = compute_scene_signature(detections)
        now = time.time()
        elapsed = now - self._last_announced_at

        if not force and sig == self._last_signature and elapsed < self.cooldown_sec:
            return False, "Suppressed duplicate announcement (scene unchanged)."

        message = format_announcement(
            detections=detections,
            announce_people_count=announce_people_count,
            announce_positions=announce_positions,
        )
        queued, status = self.speak(message, force=force)
        if queued:
            self._last_signature = sig
        return queued, status

    def reset_dedup(self) -> None:
        self._last_signature = ()
        self._last_announced_at = 0.0
