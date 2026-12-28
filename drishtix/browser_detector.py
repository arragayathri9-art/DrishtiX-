"""DRISHTIX — Zero-TURN, 100% in-browser real-time webcam detection (ONNX Runtime Web).

Uses the exported `static/drishtix_final_model.onnx` model directly inside the
user's browser via WebAssembly (`onnxruntime-web`), with `getUserMedia`, Canvas
bounding-box + LEFT/CENTRE/RIGHT overlays, NMS, and Web Speech API voice alerts.

Works behind ANY firewall/NAT on laptops and phones with zero WebRTC/TURN setup.
"""

from __future__ import annotations

import json

import streamlit.components.v1 as components

from drishtix.config import CLASS_COLORS_HEX, CLASS_NAMES, PROJECT_ROOT

ONNX_FILENAME = "drishtix_final_model.onnx"
ONNX_LOCAL_PATH = PROJECT_ROOT / "static" / ONNX_FILENAME
GITHUB_RAW_ONNX_URL = (
    f"https://raw.githubusercontent.com/arragayathri9-art/DrishtiX-/main/static/{ONNX_FILENAME}"
)


def onnx_model_exists() -> bool:
    return ONNX_LOCAL_PATH.is_file()


def render_browser_live_detector(
    confidence_threshold: float = 0.35,
    voice_enabled: bool = True,
    voice_rate_wpm: int = 165,
    voice_cooldown_sec: float = 6.0,
    show_zone_guides: bool = True,
    announce_people_count: bool = True,
    announce_positions: bool = True,
) -> None:
    """Embed the self-contained pure-black OLED live webcam detector."""
    cfg_json = json.dumps(
        {
            "classes": CLASS_NAMES,
            "colors": CLASS_COLORS_HEX,
            "onnxFilename": ONNX_FILENAME,
            "githubFallbackUrl": GITHUB_RAW_ONNX_URL,
            "confThreshold": confidence_threshold,
            "voiceEnabled": voice_enabled,
            "voiceRate": round(max(0.6, min(1.8, voice_rate_wpm / 165.0)), 2),
            "voiceCooldownMs": int(max(1.5, voice_cooldown_sec) * 1000),
            "showZones": show_zone_guides,
            "announcePeople": announce_people_count,
            "announcePositions": announce_positions,
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #000000;
    color: #FAFAFA;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }}
  .shell {{
    background: #09090B;
    border: 1px solid #202024;
    border-radius: 16px;
    padding: 14px;
  }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  button {{
    border-radius: 10px;
    font-weight: 600;
    font-size: 13px;
    padding: 9px 16px;
    cursor: pointer;
    transition: all 0.15s ease;
    border: 1px solid #2E2E34;
    background: #111114;
    color: #FAFAFA;
  }}
  button:hover:not(:disabled) {{ background: #1E1E22; border-color: #52525B; }}
  button:disabled {{ opacity: 0.42; cursor: not-allowed; }}
  button.primary {{
    background: #FFFFFF;
    color: #000000;
    border-color: #FFFFFF;
  }}
  button.primary:hover:not(:disabled) {{ background: #E4E4E7; }}
  button.danger {{
    background: rgba(239, 68, 68, 0.14);
    color: #FCA5A5;
    border-color: rgba(239, 68, 68, 0.4);
  }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #141418;
    border: 1px solid #2E2E34;
    color: #D4D4D8;
  }}
  .status-pill.ok {{
    background: rgba(34, 197, 94, 0.12);
    border-color: rgba(34, 197, 94, 0.35);
    color: #86EFAC;
  }}
  .status-pill.err {{
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.35);
    color: #FCA5A5;
  }}
  .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: #A1A1AA;
  }}
  .status-pill.ok .dot {{ background: #22C55E; box-shadow: 0 0 8px #22C55E; }}
  .status-pill.err .dot {{ background: #EF4444; }}
  .stage {{
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    max-height: 490px;
    background: #000000;
    border: 1px solid #202024;
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  video {{ display: none; }}
  canvas#overlay {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .placeholder {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 20px;
    color: #A1A1AA;
    gap: 8px;
  }}
  .placeholder h3 {{
    color: #FAFAFA;
    font-size: 16px;
    font-weight: 600;
  }}
  .placeholder p {{
    font-size: 13px;
    max-width: 420px;
    line-height: 1.5;
  }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 12px;
  }}
  .mcard {{
    background: #000000;
    border: 1px solid #202024;
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .mlabel {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #71717A;
    text-transform: uppercase;
  }}
  .mval {{
    font-size: 20px;
    font-weight: 700;
    color: #FAFAFA;
    margin-top: 2px;
  }}
  .det-row {{
    margin-top: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    min-height: 28px;
    align-items: center;
  }}
  .chip {{
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: #141418;
    border: 1px solid #2E2E34;
    color: #FAFAFA;
  }}
  .voice-line {{
    margin-top: 8px;
    font-size: 12px;
    color: #A1A1AA;
  }}
  @media (max-width: 600px) {{
    .metrics {{ grid-template-columns: repeat(2, 1fr); }}
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="controls">
      <button id="btnStart" class="primary">Start Live Detection</button>
      <button id="btnStop" class="danger" disabled>Stop</button>
      <button id="btnFlip" disabled>Switch Camera</button>
    </div>
    <div id="statusPill" class="status-pill"><span class="dot"></span><span id="statusText">Ready (runs in your browser)</span></div>
  </div>

  <div class="stage">
    <video id="video" playsinline muted autoplay></video>
    <canvas id="overlay"></canvas>
    <div id="placeholder" class="placeholder">
      <h3>Live Browser AI — Zero Cloud Lag</h3>
      <p>Your trained <b>DRISHTIX</b> SSD-Lite model (~9 MB ONNX) runs <b>100% locally inside your browser</b>.
      No WebRTC, no TURN server, and no video ever leaves your device. Press <b>Start Live Detection</b> and allow camera access.</p>
    </div>
  </div>

  <div class="metrics">
    <div class="mcard"><div class="mlabel">Objects</div><div id="mObjects" class="mval">0</div></div>
    <div class="mcard"><div class="mlabel">People</div><div id="mPeople" class="mval">0</div></div>
    <div class="mcard"><div class="mlabel">Inference</div><div id="mInf" class="mval">—</div></div>
    <div class="mcard"><div class="mlabel">FPS</div><div id="mFps" class="mval">—</div></div>
  </div>

  <div id="detRow" class="det-row"><span style="color:#71717A;font-size:12px;">Detected objects will appear here live…</span></div>
  <div id="voiceLine" class="voice-line">Voice: ready</div>
</div>

<canvas id="prep" width="320" height="320" style="display:none;"></canvas>

<script>
const CFG = {cfg_json};
const ortCdn = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.wasmPaths = ortCdn;
ort.env.wasm.numThreads = 1;

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const prepCanvas = document.getElementById("prep");
const prepCtx = prepCanvas.getContext("2d", {{ willReadFrequently: true }});
const placeholder = document.getElementById("placeholder");
const btnStart = document.getElementById("btnStart");
const btnStop = document.getElementById("btnStop");
const btnFlip = document.getElementById("btnFlip");
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const mObjects = document.getElementById("mObjects");
const mPeople = document.getElementById("mPeople");
const mInf = document.getElementById("mInf");
const mFps = document.getElementById("mFps");
const detRow = document.getElementById("detRow");
const voiceLine = document.getElementById("voiceLine");

let session = null;
let stream = null;
let running = false;
let busy = false;
let facingMode = "environment";
let lastFrameTs = 0;
let lastSig = "";
let lastSpokenAt = 0;
let lastDets = [];

function setStatus(text, kind = "") {{
  statusText.textContent = text;
  statusPill.className = "status-pill" + (kind ? " " + kind : "");
}}

function candidateModelUrls() {{
  const urls = [];
  try {{
    const p = window.parent && window.parent.location;
    if (p && p.origin && p.origin.startsWith("http")) {{
      const base = p.pathname.endsWith("/") ? p.pathname : p.pathname + "/";
      urls.push(p.origin + base + "app/static/" + CFG.onnxFilename);
      urls.push(p.origin + "/app/static/" + CFG.onnxFilename);
    }}
  }} catch (e) {{}}
  urls.push(CFG.githubFallbackUrl);
  return [...new Set(urls)];
}}

async function loadModel() {{
  if (session) return session;
  setStatus("Downloading AI model (~9 MB)…");
  const urls = candidateModelUrls();
  let lastErr = null;
  for (const url of urls) {{
    try {{
      const res = await fetch(url);
      if (!res.ok) continue;
      const buf = await res.arrayBuffer();
      setStatus("Initializing browser AI engine…");
      session = await ort.InferenceSession.create(buf, {{
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      }});
      setStatus("Model ready in browser", "ok");
      return session;
    }} catch (err) {{
      lastErr = err;
    }}
  }}
  throw new Error("Could not load ONNX model: " + (lastErr ? lastErr.message : "all URLs failed"));
}}

function iou(a, b) {{
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const aa = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const ab = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const d = aa + ab - inter;
  return d > 0 ? inter / d : 0;
}}

function decodeDetections(boxesData, scoresData, numAnchors, numClasses) {{
  const results = [];
  for (let c = 1; c < numClasses; c++) {{
    const candidates = [];
    for (let i = 0; i < numAnchors; i++) {{
      const s = scoresData[i * numClasses + c];
      if (s >= CFG.confThreshold) {{
        candidates.push({{
          idx: i,
          score: s,
          box: [
            boxesData[i * 4],
            boxesData[i * 4 + 1],
            boxesData[i * 4 + 2],
            boxesData[i * 4 + 3],
          ],
        }});
      }}
    }}
    candidates.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const cand of candidates) {{
      if (kept.every((k) => iou(cand.box, k.box) <= 0.5)) {{
        kept.push(cand);
      }}
    }}
    for (const k of kept) {{
      const cx = (k.box[0] + k.box[2]) * 0.5;
      const pos = cx < 1 / 3 ? "LEFT" : (cx <= 2 / 3 ? "CENTRE" : "RIGHT");
      results.push({{
        label: CFG.classes[c],
        confidence: k.score,
        position: pos,
        box: k.box,
      }});
    }}
  }}
  results.sort((a, b) => b.confidence - a.confidence);
  return results;
}}

function posPhrase(pos) {{
  if (pos === "LEFT") return "on the left";
  if (pos === "RIGHT") return "on the right";
  return "in the centre";
}}

function maybeSpeak(dets) {{
  if (!CFG.voiceEnabled) {{
    voiceLine.textContent = "Voice: muted";
    return;
  }}
  if (!dets.length) {{
    lastSig = "";
    return;
  }}
  const counts = {{}};
  for (const d of dets) {{
    const key = d.label + "|" + d.position;
    counts[key] = (counts[key] || 0) + 1;
  }}
  const sig = Object.keys(counts).sort().map((k) => k + ":" + counts[k]).join(",");
  const now = Date.now();
  if (sig === lastSig && (now - lastSpokenAt) < CFG.voiceCooldownMs) return;

  const phrases = [];
  const people = dets.filter((d) => d.label === "Person");
  if (CFG.announcePeople && people.length > 0) {{
    if (people.length === 1) {{
      phrases.push(CFG.announcePositions ? `1 person detected ${{posPhrase(people[0].position)}}.` : "1 person detected.");
    }} else {{
      phrases.push(`${{people.length}} people detected.`);
    }}
  }}
  const others = dets.filter((d) => d.label !== "Person");
  const pairCounts = {{}};
  for (const d of others) {{
    const k = CFG.announcePositions ? `${{d.label}}|${{d.position}}` : d.label;
    pairCounts[k] = (pairCounts[k] || 0) + 1;
  }}
  for (const [k, cnt] of Object.entries(pairCounts).slice(0, 4)) {{
    const [lbl, pos] = k.split("|");
    const suffix = CFG.announcePositions ? " " + posPhrase(pos) : "";
    phrases.push(cnt === 1 ? `${{lbl}}${{suffix}}.` : `${{cnt}} ${{lbl}}s${{suffix}}.`);
  }}
  const text = phrases.join(" ");
  if (!text) return;

  try {{
    if ("speechSynthesis" in window) {{
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = CFG.voiceRate;
      window.speechSynthesis.speak(u);
      lastSig = sig;
      lastSpokenAt = now;
      voiceLine.textContent = "Voice: " + text;
    }}
  }} catch (e) {{}}
}}

function drawOverlay(dets) {{
  const w = canvas.width;
  const h = canvas.height;
  ctx.drawImage(video, 0, 0, w, h);

  if (CFG.showZones) {{
    ctx.save();
    ctx.strokeStyle = "rgba(212, 212, 216, 0.45)";
    ctx.lineWidth = 1;
    ctx.setLineDash([8, 8]);
    ctx.beginPath();
    ctx.moveTo(w / 3, 0); ctx.lineTo(w / 3, h);
    ctx.moveTo((2 * w) / 3, 0); ctx.lineTo((2 * w) / 3, h);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = "600 12px Inter, sans-serif";
    ctx.textAlign = "center";
    const labels = [["LEFT", w / 6], ["CENTRE", w / 2], ["RIGHT", (5 * w) / 6]];
    for (const [txt, lx] of labels) {{
      ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
      ctx.fillRect(lx - 32, 8, 64, 22);
      ctx.fillStyle = "#FAFAFA";
      ctx.fillText(txt, lx, 23);
    }}
    ctx.restore();
  }}

  for (const d of dets) {{
    const x1 = d.box[0] * w;
    const y1 = d.box[1] * h;
    const x2 = d.box[2] * w;
    const y2 = d.box[3] * h;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const color = CFG.colors[d.label] || "#38BDF8";

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, bw, bh);

    const caption = `${{d.label}} ${{(d.confidence * 100).toFixed(0)}}% | ${{d.position}}`;
    ctx.font = "700 13px Inter, sans-serif";
    const tw = ctx.measureText(caption).width;
    const tagY = Math.max(0, y1 - 24);
    ctx.fillStyle = color;
    ctx.fillRect(x1, tagY, tw + 12, 22);
    ctx.fillStyle = "#09090B";
    ctx.textAlign = "left";
    ctx.fillText(caption, x1 + 6, tagY + 15);
  }}
}}

function updateUI(dets, infMs, fps) {{
  mObjects.textContent = dets.length;
  mPeople.textContent = dets.filter((d) => d.label === "Person").length;
  mInf.textContent = infMs.toFixed(0) + " ms";
  mFps.textContent = fps.toFixed(1);
  if (!dets.length) {{
    detRow.innerHTML = '<span style="color:#71717A;font-size:12px;">No objects above threshold in this frame.</span>';
  }} else {{
    detRow.innerHTML = dets.slice(0, 8).map((d) =>
      `<span class="chip" style="border-color:${{CFG.colors[d.label] || '#3F3F46'}}">${{d.label}} ${{(d.confidence * 100).toFixed(0)}}% • ${{d.position}}</span>`
    ).join("");
  }}
}}

async function runInference() {{
  prepCtx.drawImage(video, 0, 0, 320, 320);
  const imgData = prepCtx.getImageData(0, 0, 320, 320).data;
  const hw = 320 * 320;
  const tensorData = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {{
    tensorData[i] = imgData[i * 4] / 255.0;
    tensorData[hw + i] = imgData[i * 4 + 1] / 255.0;
    tensorData[2 * hw + i] = imgData[i * 4 + 2] / 255.0;
  }}
  const inputTensor = new ort.Tensor("float32", tensorData, [1, 3, 320, 320]);
  const t0 = performance.now();
  const outputs = await session.run({{ image: inputTensor }});
  const infMs = performance.now() - t0;

  const boxes = outputs.boxes;
  const scores = outputs.scores;
  const dets = decodeDetections(boxes.data, scores.data, scores.dims[0], scores.dims[1]);
  return {{ dets, infMs }};
}}

async function tick(now) {{
  if (!running) return;
  if (video.readyState >= 2) {{
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {{
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
    }}
    drawOverlay(lastDets);
    if (!busy && session) {{
      busy = true;
      try {{
        const {{ dets, infMs }} = await runInference();
        lastDets = dets;
        const fps = lastFrameTs ? 1000 / Math.max(1, now - lastFrameTs) : 0;
        lastFrameTs = now;
        updateUI(dets, infMs, fps);
        maybeSpeak(dets);
      }} catch (err) {{
        setStatus("Inference error: " + err.message, "err");
      }} finally {{
        busy = false;
      }}
    }}
  }}
  requestAnimationFrame(tick);
}}

async function startCamera() {{
  try {{
    btnStart.disabled = true;
    await loadModel();
    setStatus("Requesting camera access…");
    stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ facingMode: {{ ideal: facingMode }}, width: {{ ideal: 640 }}, height: {{ ideal: 480 }} }},
      audio: false,
    }});
    video.srcObject = stream;
    await video.play();
    placeholder.style.display = "none";
    running = true;
    btnStop.disabled = false;
    btnFlip.disabled = false;
    setStatus("Live detection active (in-browser)", "ok");
    requestAnimationFrame(tick);
  }} catch (err) {{
    setStatus(err.message || "Camera access denied", "err");
    btnStart.disabled = false;
  }}
}}

function stopCamera() {{
  running = false;
  lastDets = [];
  if (stream) {{
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }}
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  placeholder.style.display = "flex";
  btnStart.disabled = false;
  btnStop.disabled = true;
  btnFlip.disabled = true;
  setStatus("Stopped");
}}

btnStart.addEventListener("click", startCamera);
btnStop.addEventListener("click", stopCamera);
btnFlip.addEventListener("click", async () => {{
  facingMode = facingMode === "environment" ? "user" : "environment";
  stopCamera();
  await startCamera();
}});
</script>
</body>
</html>
"""
    components.html(html, height=690, scrolling=False)
