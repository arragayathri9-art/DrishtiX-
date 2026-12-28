# DRISHTIX — AI-Powered Visual Recognition & Voice Assistance System

**DRISHTIX** is a BTech final-year assistive computer vision project featuring a custom 10-class **SSD-Lite MobileNetV3 Large** object detector (PyTorch & Torchvision), spatial zone guidance (**LEFT / CENTRE / RIGHT**), offline **text-to-speech** announcements with repeat suppression, SQLite **detection history**, **analytics**, and a dark navy **Streamlit** web dashboard.

> **Important Safety Notice**  
> DRISHTIX is an assistive research prototype developed for academic demonstration. It is **not** a medical device and **not** a replacement for a white cane, guide dog, or trained mobility aid. It does not claim reliable distance measurement or guaranteed obstacle avoidance.

---

## Project Inspection Summary (Existing Workspace)

Before creating the dashboard, the existing workspace was inspected and preserved untouched:

| Folder / File | Status Found | Notes |
| --- | --- | --- |
| `dataset/raw_images/` | **Preserved (1,430 images)** | 1,410 `.jpg` + 20 `.jpeg` across 10 class folders (`bag`: 75, `book`: 33, `bottle`: 286, `chair`: 375, `keys`: 209, `mobile_phone`: 143, `person`: 243, `spectacles`: 20, `tablet`: 29, `wallet`: 17). No files modified or deleted. |
| `model/` | **Ready (`drishtix_final_model.pth`)** | Trained PyTorch checkpoint (~9.6 MB) loaded and verified on CUDA (`NVIDIA GeForce RTX 2050`). |
| `dataset/annotations/` | **Empty** | No annotation files are present locally (project brief mentions 1,338 images and 2,789 annotations, likely stored externally such as Colab/Drive). |
| `dataset/processed/` | **Empty** | Not required for inference. |
| `backend/`, `frontend/`, `documentation/`, `notebooks/` | **Empty** | Kept intact for your project organization. |
| `.venv/` | **Ready (CUDA + Dashboard)** | Python 3.12.8 with `torch 2.15.0+cu132`, `torchvision 0.29.2+cu132`, `opencv-python 5.1.0.95`, `streamlit 1.69.0`, `pandas 3.1.2`, `altair 6.4.0`, `pyttsx3 2.99`, and CUDA GPU (`NVIDIA GeForce RTX 2050`). |

**Strict Honesty Policy:** This dashboard never fabricates detection results or pretends the model or camera is running when unavailable.

---

## Exact 10-Class Label Order

Index `0` is reserved for `Background` (Torchvision SSD-Lite convention):

| Index | Class Label | Folder in `dataset/raw_images/` |
| --- | --- | --- |
| 0 | Background | — |
| 1 | Chair | `chair` |
| 2 | Keys | `keys` |
| 3 | Spectacles | `spectacles` |
| 4 | Person | `person` |
| 5 | Tablet | `tablet` |
| 6 | Wallet | `wallet` |
| 7 | Book | `book` |
| 8 | Bag | `bag` |
| 9 | Bottle | `bottle` |
| 10 | Mobile Phone | `mobile_phone` |

---

## Dashboard Features & Pages

1. **Home Dashboard** — Branded DRISHTIX logo hero, honest live status pills (Model, PyTorch/CUDA, Camera, Voice), KPI cards (Total Objects Detected, People Count, Latest Detection, Raw Dataset Images), quick actions, missing-file diagnostic checklist, 10-class inventory grid, and recent detections.
2. **Live Detection** —
   - **Live Webcam Feed**: OpenCV stream with bounding boxes, confidence %, `LEFT / CENTRE / RIGHT` horizontal zone tags & optional guide lines, people count, inference latency (ms), FPS, SQLite logging, and deduplicated voice alerts.
   - **Test on Single Image**: Upload any `.jpg`/`.png` image or pick a real image from `dataset/raw_images/` (read-only) to run real inference once `drishtix_final_model.pth` is placed in `model/`.
3. **Voice Assistance** — Offline `pyttsx3` text-to-speech toggle, people count & position toggles, speech speed (WPM), repeat-suppression cooldown slider, custom test-speech button, deduplication reset, and session speech log.
4. **Detection History** — Searchable SQLite log (`data/drishtix_history.db`) with filters for object class, spatial position, minimum confidence, CSV export, and clear history option.
5. **Analytics** — Real detection metrics & interactive Altair charts (object-wise counts, spatial zone distribution, time volume) plus a separate **Dataset Inventory (Read-Only)** tab visualizing the 1,430 images currently on disk.
6. **Settings** — Camera scanner & selector, confidence threshold, zone guide overlay toggle, logging interval, voice settings, custom checkpoint path override, compute device selector (`auto` / `cuda` / `cpu`), manual model reload, and environment diagnostics table.

---

## Folder Structure (Added Modules)

```text
DrishtiX/
├── app.py                      # Main Streamlit dashboard (6 pages)
├── drishtix/
│   ├── __init__.py
│   ├── config.py               # Exact 10 class names, paths, colors, safety notice
│   ├── model_engine.py         # Real PyTorch SSD-Lite MobileNetV3 Large loader & inference
│   ├── camera.py               # OpenCV webcam discovery & safe stream wrapper
│   ├── voice.py                # Thread-safe pyttsx3 TTS + deduplication queue
│   ├── storage.py              # SQLite detection history & JSON settings persistence
│   ├── dataset_info.py         # Read-only raw dataset & model file inspector
│   └── ui_components.py        # Dark navy/blue CSS theme, SVG logo, cards, Altair charts
├── .streamlit/
│   └── config.toml             # Native dark navy Streamlit theme configuration
├── data/                       # Created automatically at runtime (SQLite DB + settings.json)
├── model/
│   └── drishtix_final_model.pth # Trained SSD-Lite MobileNetV3 Large checkpoint
├── dataset/                    # Existing project dataset (UNTOUCHED)
├── pyrefly.toml                # Editor/type-checker config pointing to .venv
├── .vscode/settings.json       # Default Python interpreter set to .venv
├── requirements.txt
├── run_dashboard.bat
└── README.md
```

---

## Setup & Running Locally (Windows)

### Step 1: Add your trained model checkpoint
Copy your trained PyTorch checkpoint into:
```text
model\drishtix_final_model.pth
```
*(Alternatively, place it in the project root or enter its full path in **Settings → Custom Model Checkpoint Path**.)*

The loader automatically supports:
- Plain `state_dict` (`torch.save(model.state_dict(), ...)`)
- Wrapped checkpoint dicts (`model_state_dict`, `state_dict`, `model`, `net`, `weights`)
- `DataParallel` checkpoints (`module.` key prefix stripping)
- Full serialized `nn.Module` (prefers `weights_only=True` first, with warning on fallback)

### Step 2: Install dashboard packages into `.venv` (Recommended for GPU/CUDA)
Your existing `.venv` already has CUDA PyTorch + Torchvision + OpenCV. Install the remaining dashboard packages once:

```powershell
.venv\Scripts\python.exe -m pip install streamlit pandas altair pyttsx3 pywin32
```

### Step 3: Launch the dashboard
```powershell
.venv\Scripts\streamlit.exe run app.py
```
Or simply double-click `run_dashboard.bat`.

The dashboard opens in your browser at `http://localhost:8501`.

*(Note: If you run the dashboard with system `python -m streamlit run app.py`, the UI will start for visual inspection, but Torchvision is missing in system Python, so real AI inference will remain honestly disabled until run from `.venv`.)*

---

## Cloud Deployment (Streamlit Community Cloud)

This repository is ready for **Streamlit Community Cloud** (`https://share.streamlit.io`):
- `packages.txt` installs `libgl1` and `libglib2.0-0` for headless OpenCV on Linux.
- `requirements.txt` uses lightweight CPU PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`) and `opencv-python-headless`.
- `model/drishtix_final_model.pth` (~9.6 MB) is included in Git so the deployed app loads the real trained model immediately.
- **Live Detection → Live Browser Video** uses **`streamlit-webrtc` + PyAV** for continuous **real-time video webcam streaming** directly in desktop and mobile browsers (no snapshot-taking needed!).
- **Voice Assistance** automatically falls back to the browser's **Web Speech API** (`window.speechSynthesis`) when offline `pyttsx3` isn't available on Linux cloud containers.
- `.gitignore` excludes `.venv/`, `dataset/raw_images/`, and local `data/`.

**Steps:**
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **New app**, pick repository **`arragayathri9-art/DrishtiX-`**, branch **`main`**, main file **`app.py`**.
3. Click **Deploy!**

### Fixing WebRTC Live Video Behind Cloud Firewalls (TURN Server)
Streamlit Community Cloud sits behind strict NAT/firewalls. If **Live Browser Video** works locally on `localhost` but hangs on *"Taking longer than usual"* or stays black after deploying, add a **free TURN server** (e.g., [Metered.ca OpenRelay](https://www.metered.ca/tools/openrelay/) or Twilio) under **Manage app → Settings → Secrets**:

```toml
[webrtc]
turn_url = "turn:standard.relay.metered.ca:80"
turn_username = "YOUR_USERNAME"
turn_password = "YOUR_PASSWORD"
```

*(Or use `metered_credentials_url = "https://<your-app>.metered.live/api/v1/turn/credentials?apiKey=YOUR_KEY"`.)*  
DRISHTIX loads these automatically — never commit real credentials to Git!

---

## Troubleshooting

- **"Model File Missing"**: Copy `drishtix_final_model.pth` into `model\` and click **Load / Reload Model Checkpoint** in **Settings**.
- **"Checkpoint architecture or class count mismatch"**: Ensure the checkpoint was trained with `torchvision.models.detection.ssdlite320_mobilenet_v3_large` and `num_classes=11` (background + 10 DrishtiX classes).
- **"Torchvision Missing"**: Make sure you launch using `.venv\Scripts\streamlit.exe run app.py`.
- **"No accessible webcams detected"**: Close Zoom/Teams/Camera app, verify Windows camera privacy permissions, and click **Scan Connected Cameras** in **Settings**.
- **"TTS Unavailable"**: Install `pyttsx3` (and `pywin32` on Windows) inside the active Python environment.
