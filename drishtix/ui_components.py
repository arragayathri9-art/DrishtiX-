"""DRISHTIX — Obsidian Black AI UI styling, SVG branding, KPI cards, and Altair charts."""

from __future__ import annotations

import html
import json
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from drishtix.config import CLASS_COLORS_HEX, SAFETY_DISCLAIMER


def render_html(fragment: str) -> None:
    """Safely render raw HTML via Streamlit without CommonMark 4-space code blocks."""
    compact = " ".join(line.strip() for line in fragment.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def speak_in_browser(text: str, rate_wpm: int = 165) -> None:
    """Trigger Web Speech API speech inside the user's browser (cloud fallback)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return
    # Typical Web Speech rate: 1.0 ~= 165 wpm, clamped safely to [0.6, 1.8]
    speech_rate = max(0.6, min(1.8, rate_wpm / 165.0))
    js_text = json.dumps(cleaned)
    components.html(
        f"""
        <script>
        (function() {{
          try {{
            if (!('speechSynthesis' in window)) return;
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance({js_text});
            u.rate = {speech_rate:.2f};
            window.speechSynthesis.speak(u);
          }} catch (e) {{}}
        }})();
        </script>
        """,
        height=0,
    )


LOGO_SVG = (
    '<svg width="48" height="48" viewBox="0 0 64 64" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
    '<defs>'
    '<linearGradient id="dxRim" x1="4" y1="4" x2="60" y2="60" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#FFFFFF"/>'
    '<stop offset="55%" stop-color="#A1A1AA"/>'
    '<stop offset="100%" stop-color="#3F3F46"/>'
    '</linearGradient>'
    '<radialGradient id="dxCore" cx="50%" cy="50%" r="50%">'
    '<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.16"/>'
    '<stop offset="100%" stop-color="#000000" stop-opacity="0"/>'
    '</radialGradient>'
    '</defs>'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="#09090B" stroke="url(#dxRim)" stroke-width="1.8"/>'
    '<circle cx="32" cy="32" r="21" fill="url(#dxCore)"/>'
    '<path d="M12 32C17.5 22 24.5 18 32 18C39.5 18 46.5 22 52 32C46.5 42 39.5 46 32 46C24.5 46 17.5 42 12 32Z" '
    'stroke="#FAFAFA" stroke-width="2.4" stroke-linejoin="round"/>'
    '<circle cx="32" cy="32" r="8" stroke="#D4D4D8" stroke-width="2"/>'
    '<circle cx="32" cy="32" r="3.4" fill="#FAFAFA"/>'
    '<circle cx="35.1" cy="28.9" r="1.25" fill="#22C55E"/>'
    '</svg>'
)

LOGO_SVG_SM = LOGO_SVG.replace('width="48" height="48"', 'width="38" height="38"')

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg-black: #000000;
  --bg-elev-1: #09090B;
  --bg-elev-2: #111114;
  --border: #202024;
  --border-hover: #3F3F46;
  --text-primary: #FAFAFA;
  --text-secondary: #A1A1AA;
  --text-muted: #71717A;
  --ok: #22C55E;
  --warn: #F59E0B;
  --err: #EF4444;
  --info: #E4E4E7;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--text-primary);
}

.stApp {
  background: #000000;
  color: var(--text-primary);
}

/* Transparent sleek top toolbar */
header[data-testid="stHeader"] {
  background: rgba(0, 0, 0, 0.85);
  backdrop-filter: blur(8px);
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 2.4rem;
  max-width: 1400px;
}

/* Dividers */
hr {
  border-color: #1C1C1F !important;
}

/* Sidebar — OLED Black */
section[data-testid="stSidebar"] {
  background: #050506;
  border-right: 1px solid #1C1C1F;
}
section[data-testid="stSidebar"] .stRadio > div {
  gap: 0.28rem;
}
section[data-testid="stSidebar"] .stRadio label {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
  padding: 0.6rem 0.88rem;
  width: 100%;
  transition: all 0.16s ease;
  cursor: pointer;
}
section[data-testid="stSidebar"] .stRadio label p {
  color: #A1A1AA !important;
  font-weight: 500 !important;
  font-size: 0.9rem !important;
}
section[data-testid="stSidebar"] .stRadio label:hover {
  background: #111114;
  border-color: #27272A;
}
section[data-testid="stSidebar"] .stRadio label:hover p {
  color: #FAFAFA !important;
}
/* Hide native radio circles cleanly across Streamlit versions */
section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"],
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:not(:has([data-testid="stMarkdownContainer"])),
section[data-testid="stSidebar"] [data-testid="stRadio"] svg {
  display: none !important;
}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  background: #141418;
  border-color: #3F3F46;
  box-shadow: inset 2px 0 0 #FAFAFA;
}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

/* Sidebar Brand */
.dx-side-brand {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  padding: 0.1rem 0 0.95rem 0;
  border-bottom: 1px solid #1C1C1F;
  margin-bottom: 0.9rem;
}
.dx-side-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.28rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #FAFAFA;
  line-height: 1.1;
}
.dx-side-sub {
  font-size: 0.65rem;
  font-weight: 600;
  color: #71717A;
  letter-spacing: 0.12em;
  margin-top: 0.14rem;
}

/* Hero Banner — Minimal Obsidian */
.dx-hero {
  background:
    radial-gradient(ellipse 55% 90% at 95% 0%, rgba(255, 255, 255, 0.06), transparent 65%),
    #09090B;
  border: 1px solid #222226;
  border-radius: 18px;
  padding: 1.4rem 1.7rem;
  margin-bottom: 1rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
}
.dx-hero-brand {
  display: flex;
  align-items: center;
  gap: 1rem;
}
.dx-hero-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 2rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  line-height: 1.05;
  color: #FFFFFF;
  margin: 0;
}
.dx-hero-sub {
  color: #A1A1AA;
  font-size: 0.9rem;
  margin: 0.3rem 0 0 0;
}
.dx-hero-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
}
.dx-version-pill {
  background: #141418;
  color: #D4D4D8;
  border: 1px solid #2E2E34;
  border-radius: 999px;
  font-size: 0.71rem;
  font-weight: 600;
  padding: 0.3rem 0.78rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.dx-gpu-pill {
  background: rgba(34, 197, 94, 0.10);
  color: #86EFAC;
  border: 1px solid rgba(34, 197, 94, 0.32);
  border-radius: 999px;
  font-size: 0.71rem;
  font-weight: 600;
  padding: 0.3rem 0.78rem;
  letter-spacing: 0.04em;
}

/* Section Headers */
.dx-page-header {
  margin-bottom: 1.15rem;
  padding-bottom: 0.8rem;
  border-bottom: 1px solid #1C1C1F;
}
.dx-page-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 1.62rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #FFFFFF;
  margin: 0;
}
.dx-page-desc {
  color: #A1A1AA;
  font-size: 0.9rem;
  margin-top: 0.25rem;
}

/* KPI Cards — Crisp Matte Black */
.dx-card {
  background: #09090B;
  border: 1px solid #202024;
  border-top: 2px solid var(--card-accent, #FAFAFA);
  border-radius: 14px;
  padding: 1.15rem 1.25rem;
  height: 100%;
  transition: border-color 0.18s ease, background 0.18s ease, transform 0.18s ease;
}
.dx-card:hover {
  background: #0F0F12;
  border-color: #3F3F46;
  border-top-color: var(--card-accent, #FFFFFF);
  transform: translateY(-2px);
}
.dx-kpi-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #71717A;
  margin-bottom: 0.52rem;
}
.dx-kpi-value {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 2.1rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #FFFFFF;
  line-height: 1.08;
}
.dx-kpi-value-sm {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 1.48rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.18;
}
.dx-kpi-foot {
  font-size: 0.78rem;
  color: #A1A1AA;
  margin-top: 0.48rem;
}

/* Status Pills */
.dx-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  padding: 0.26rem 0.7rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.01em;
}
.dx-pill-ok {
  background: rgba(34, 197, 94, 0.10);
  color: #86EFAC;
  border: 1px solid rgba(34, 197, 94, 0.30);
}
.dx-pill-warn {
  background: rgba(245, 158, 11, 0.10);
  color: #FCD34D;
  border: 1px solid rgba(245, 158, 11, 0.30);
}
.dx-pill-err {
  background: rgba(239, 68, 68, 0.10);
  color: #FCA5A5;
  border: 1px solid rgba(239, 68, 68, 0.32);
}
.dx-pill-info {
  background: #141418;
  color: #E4E4E7;
  border: 1px solid #2E2E34;
}
.dx-dot {
  width: 6.5px;
  height: 6.5px;
  border-radius: 50%;
  display: inline-block;
}
.dx-dot-ok { background: #22C55E; box-shadow: 0 0 8px #22C55E; }
.dx-dot-warn { background: #F59E0B; }
.dx-dot-err { background: #EF4444; }
.dx-dot-info { background: #D4D4D8; }

/* Inline aligned status strip next to quick actions */
.dx-inline-status {
  border-radius: 10px;
  padding: 0.48rem 0.92rem;
  font-size: 0.84rem;
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  min-height: 2.5rem;
}
.dx-inline-ok {
  background: rgba(34, 197, 94, 0.08);
  border: 1px solid rgba(34, 197, 94, 0.28);
  color: #BBF7D0;
}
.dx-inline-warn {
  background: rgba(245, 158, 11, 0.08);
  border: 1px solid rgba(245, 158, 11, 0.28);
  color: #FDE68A;
}

/* Class grid chip */
.dx-class-chip {
  background: #09090B;
  border: 1px solid #202024;
  border-radius: 11px;
  padding: 0.68rem 0.9rem;
  margin-bottom: 0.5rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  transition: border-color 0.16s ease, background 0.16s ease;
}
.dx-class-chip:hover {
  background: #111114;
  border-color: #3F3F46;
}
.dx-class-name {
  font-weight: 600;
  color: #F4F4F5;
  font-size: 0.89rem;
}
.dx-class-idx {
  font-size: 0.72rem;
  font-weight: 600;
  color: #52525B;
  margin-right: 0.5rem;
}
.dx-class-count {
  font-size: 0.74rem;
  color: #D4D4D8;
  background: #18181B;
  border: 1px solid #27272A;
  padding: 0.17rem 0.56rem;
  border-radius: 999px;
  font-weight: 600;
}

/* Info Panel */
.dx-panel {
  background: #09090B;
  border: 1px solid #202024;
  border-radius: 14px;
  padding: 0.92rem 1.25rem;
  margin-bottom: 0.95rem;
}
.dx-panel-title {
  font-weight: 600;
  font-size: 0.93rem;
  color: #FAFAFA;
  margin-bottom: 0.38rem;
}

/* Safety Banner */
.dx-safety {
  background: #09090B;
  border: 1px solid #27272A;
  border-left: 3px solid #F59E0B;
  border-radius: 11px;
  padding: 0.82rem 1.12rem;
  margin-top: 1.4rem;
  color: #A1A1AA;
  font-size: 0.82rem;
  line-height: 1.5;
}
.dx-safety strong {
  color: #FCD34D;
}

/* Expander */
div[data-testid="stExpander"] {
  background: #09090B;
  border: 1px solid #202024 !important;
  border-radius: 12px !important;
}

/* Buttons — Crisp White Primary / Matte Black Secondary */
.stButton > button {
  background: #0E0E11;
  color: #FAFAFA;
  border: 1px solid #2E2E34;
  border-radius: 10px;
  font-weight: 600;
  font-size: 0.88rem;
  min-height: 2.5rem;
  transition: all 0.16s ease;
}
.stButton > button:hover {
  background: #18181C;
  border-color: #52525B;
  color: #FFFFFF;
}
.stButton > button[kind="primary"] {
  background: #FFFFFF;
  color: #000000;
  border: 1px solid #FFFFFF;
}
.stButton > button[kind="primary"]:hover {
  background: #E4E4E7;
  color: #000000;
  border-color: #E4E4E7;
}
.stButton > button:disabled {
  background: #0B0B0D !important;
  color: #52525B !important;
  border-color: #1F1F23 !important;
}

/* Tabs */
button[data-baseweb="tab"] {
  color: #71717A !important;
  font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #FFFFFF !important;
}

/* DataFrames */
div[data-testid="stDataFrame"] {
  border: 1px solid #202024;
  border-radius: 12px;
  overflow: hidden;
}

/* Metrics inside live feed */
div[data-testid="stMetric"] {
  background: #09090B;
  border: 1px solid #202024;
  border-radius: 12px;
  padding: 0.7rem 0.9rem;
}
</style>
"""


def inject_theme() -> None:
    """Apply DrishtiX pure-black OLED CSS theme."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render logo and app title inside sidebar."""
    render_html(
        f'<div class="dx-side-brand">'
        f"{LOGO_SVG_SM}"
        f'<div><div class="dx-side-title">DRISHTIX</div>'
        f'<div class="dx-side-sub">VISUAL ASSISTANCE AI</div></div>'
        f"</div>"
    )


def render_hero(badge_text: str = "BTech Final-Year Prototype", runtime_badge: str = "") -> None:
    """Render top brand hero banner on the Home Dashboard."""
    gpu_html = f'<span class="dx-gpu-pill">{html.escape(runtime_badge)}</span>' if runtime_badge else ""
    render_html(
        f'<div class="dx-hero">'
        f'<div class="dx-hero-brand">{LOGO_SVG}'
        f'<div><h1 class="dx-hero-title">DRISHTIX</h1>'
        f'<p class="dx-hero-sub">AI-Powered Visual Recognition &amp; Voice Assistance System for Visually Impaired People</p>'
        f"</div></div>"
        f'<div class="dx-hero-badges">{gpu_html}<span class="dx-version-pill">{html.escape(badge_text)}</span></div>'
        f"</div>"
    )


def render_page_header(title: str, description: str) -> None:
    render_html(
        f'<div class="dx-page-header">'
        f'<h2 class="dx-page-title">{html.escape(title)}</h2>'
        f'<div class="dx-page-desc">{html.escape(description)}</div>'
        f"</div>"
    )


def status_pill(label: str, state: str = "info") -> str:
    """Return HTML pill for ok / warn / err / info state."""
    safe_state = state if state in ("ok", "warn", "err", "info") else "info"
    return (
        f'<span class="dx-pill dx-pill-{safe_state}">'
        f'<span class="dx-dot dx-dot-{safe_state}"></span>'
        f"{html.escape(label)}</span>"
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    small_value: bool = False,
    accent: str = "#FAFAFA",
) -> None:
    val_cls = "dx-kpi-value-sm" if small_value else "dx-kpi-value"
    render_html(
        f'<div class="dx-card" style="--card-accent:{html.escape(accent)};">'
        f'<div class="dx-kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        f'<div class="dx-kpi-foot">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def render_safety_footer() -> None:
    render_html(
        f'<div class="dx-safety">'
        f"<strong>Safety &amp; Assistive Use Notice:</strong> {html.escape(SAFETY_DISCLAIMER)}"
        f"</div>"
    )


def _dark_chart_theme(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            labelColor="#D4D4D8",
            titleColor="#71717A",
            gridColor="#1C1C1F",
            domainColor="#27272A",
        )
        .configure_legend(labelColor="#D4D4D8", titleColor="#71717A")
    )


def build_object_count_chart(by_object: list[dict[str, Any]], label_key: str = "object_name") -> alt.Chart:
    df = pd.DataFrame(by_object)
    df["color"] = df[label_key].map(lambda k: CLASS_COLORS_HEX.get(str(k), "#E4E4E7"))
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, height=22)
        .encode(
            x=alt.X("count:Q", title="Count"),
            y=alt.Y(f"{label_key}:N", sort="-x", title=None),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip(f"{label_key}:N", title="Class"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(height=max(260, 32 * len(df)))
    )
    return _dark_chart_theme(chart)


def build_position_chart(by_position: list[dict[str, Any]]) -> alt.Chart:
    df = pd.DataFrame(by_position)
    color_scale = alt.Scale(
        domain=["LEFT", "CENTRE", "RIGHT"],
        range=["#E4E4E7", "#22C55E", "#A1A1AA"],
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=48)
        .encode(
            x=alt.X("position:N", sort=["LEFT", "CENTRE", "RIGHT"], title="Spatial Zone"),
            y=alt.Y("count:Q", title="Detections"),
            color=alt.Color("position:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("position:N", title="Zone"),
                alt.Tooltip("count:Q", title="Detections"),
            ],
        )
        .properties(height=270)
    )
    return _dark_chart_theme(chart)


def build_timeline_chart(by_time: list[dict[str, Any]]) -> alt.Chart:
    df = pd.DataFrame(by_time)
    chart = (
        alt.Chart(df)
        .mark_area(
            line={"color": "#FAFAFA", "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(255, 255, 255, 0.22)", offset=0),
                    alt.GradientStop(color="rgba(255, 255, 255, 0.0)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
            point={"filled": True, "fill": "#FFFFFF", "size": 48},
        )
        .encode(
            x=alt.X("hour_bucket:N", title="Time Bucket (YYYY-MM-DD HH)"),
            y=alt.Y("count:Q", title="Detections"),
            tooltip=[
                alt.Tooltip("hour_bucket:N", title="Hour"),
                alt.Tooltip("count:Q", title="Detections"),
            ],
        )
        .properties(height=260)
    )
    return _dark_chart_theme(chart)
