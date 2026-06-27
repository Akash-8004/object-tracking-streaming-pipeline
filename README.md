# 🎯 Real-Time Object Detection, Tracking & UDP Streaming

> Computer vision pipeline with **YOLOv8 Nano** detection, **ByteTrack** multi-object tracking, and **UDP video streaming** — built with clean modular architecture in Python.

---

## ✨ Features

| Capability                      | Details                                                                                                                  |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| **Object Detection**      | YOLOv8 Nano — 80 COCO classes, auto GPU/CPU selection                                                                   |
| **Multi-Object Tracking** | ByteTrack — persistent IDs, occlusion handling (30-frame buffer), automatic track init/deletion                         |
| **Visualization**         | Color-coded bounding boxes, class labels, confidence scores, track IDs, fading trajectory trails, FPS & object count HUD |
| **UDP Streaming**         | JPEG-encoded frames streamed via custom packet protocol with application-level fragmentation                             |
| **Input**                 | Webcam (live) or video file                                                                                              |
| **Output**                | Annotated video saved to`outputs/` + real-time UDP stream                                                              |
| **Configuration**         | Single`config.yaml` for all parameters — zero code changes needed                                                     |

---

## 📁 Project Structure

```
vyorius/
├── config/
│   ├── __init__.py
│   └── settings.py              # Pydantic config loader with validation
├── detection/
│   ├── __init__.py
│   └── detector.py              # YOLOv8 wrapper + native ByteTrack integration
├── tracking/
│   ├── __init__.py
│   └── tracker.py               # Per-ID trajectory storage + stale track pruning
├── visualization/
│   ├── __init__.py
│   └── visualizer.py            # All OpenCV drawing (boxes, labels, trails, HUD)
├── networking/
│   ├── __init__.py
│   ├── packet.py                # UDP packet protocol (24-byte header + fragmentation)
│   ├── stream_server.py         # FrameStreamer — JPEG encode + fragment + UDP send
│   └── stream_client.py         # FrameReceiver — reassemble + decode + display
├── utils/
│   ├── __init__.py
│   └── fps.py                   # Smoothed FPS counter (exponential moving average)
├── models/                      # Model weights directory (auto-downloaded)
├── outputs/                     # Saved output videos
├── videos/                      # Input video files
├── config.yaml                  # All tunable parameters
├── main.py                      # Pipeline orchestrator
├── requirements.txt             # Dependencies
└── README.md
```

---

## 🚀 Setup Instructions

### Prerequisites

- **Python 3.11+**
- **Webcam** (optional — can use video files)
- **GPU** (optional — CUDA auto-detected, falls back to CPU)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Akash-8004/object-tracking-streaming-pipeline.git
cd object-tracking-streaming-pipeline

# 2. Create virtual environment
python -m venv venv

# 3. Activate
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

> **Note:** YOLOv8n weights (~6 MB) are auto-downloaded on first run by the Ultralytics library.

---

## ▶️ Run Instructions

### Basic Usage (webcam)

```bash
python main.py
```

### With a Video File

```bash
python main.py --source videos/cars_on_road.mp4   #"cars_on_road.mp4" this is an demo video in repo You can use your own video
```

### With UDP Streaming (two terminals)

```bash
# Terminal 1 — Server (CV pipeline + streaming)
python main.py --source videos/cars_on_road.mp4

# Terminal 2 — Client (receives and displays stream)
python -m networking.stream_client
```

### CLI Options

```bash
python main.py --config config.yaml --source videos/cars_on_road.mp4
python -m networking.stream_client --host 0.0.0.0 --port 9999
```

### Controls

| Key        | Action            |
| ---------- | ----------------- |
| `q`      | Quit              |
| `ESC`    | Quit              |
| `Ctrl+C` | Graceful shutdown |

---

## ⚙️ Configuration

All parameters are in `config.yaml`:

```yaml
# ── Model ─────────────────────────────────────────────────
model_path: "yolov8n.pt"          # Auto-downloads if missing
device: "auto"                     # "auto" | "cpu" | "cuda"

# ── Detection ────────────────────────────────────────────
confidence_threshold: 0.25
iou_threshold: 0.45

# ── Input / Output ───────────────────────────────────────
video_source: 0                    # 0 = webcam, or "videos/input.mp4"
output_dir: "outputs"

# ── Tracker (ByteTrack) ─────────────────────────────────
tracker:
  track_high_thresh: 0.25
  track_low_thresh: 0.1
  new_track_thresh: 0.25
  track_buffer: 30                 # Occlusion tolerance (frames)
  match_thresh: 0.8

# ── Visualization ────────────────────────────────────────
visualization:
  trajectory_length: 30            # Trail length (past positions)
  show_fps: true
  show_count: true
  bbox_thickness: 2
  font_scale: 0.6
  trajectory_thickness: 2

# ── Streaming (UDP) ──────────────────────────────────────
streaming:
  enabled: true                    # Set false to disable streaming
  host: "127.0.0.1"
  port: 9999
  jpeg_quality: 80                 # 1-100 (lower = smaller packets)
  chunk_size: 1400                 # MTU-safe packet size
```

---

## 🏗️ Architecture

```
Video Source → Detector (YOLOv8n + ByteTrack) → Track Manager → Visualizer → Display / Save
                                                                                  ↓
                                                                           FrameStreamer
                                                                                  ↓ UDP
                                                                           Stream Client
```

### Module Responsibilities

| Module                          | Responsibility                                                               |
| ------------------------------- | ---------------------------------------------------------------------------- |
| `config/settings.py`          | Loads and validates YAML config via Pydantic (fail-fast)                     |
| `detection/detector.py`       | YOLOv8 inference + native ByteTrack tracking (`model.track(persist=True)`) |
| `tracking/tracker.py`         | Per-ID trajectory storage using`deque` + automatic stale track cleanup     |
| `visualization/visualizer.py` | All OpenCV drawing — boxes, labels, fading trails, semi-transparent HUD     |
| `networking/packet.py`        | Binary packet protocol (24-byte header) + application-level fragmentation    |
| `networking/stream_server.py` | JPEG encode → fragment → UDP send (fire-and-forget)                        |
| `networking/stream_client.py` | Receive → reassemble by frame ID → JPEG decode → display with HUD         |
| `utils/fps.py`                | Smoothed FPS counter using exponential moving average (α=0.1)               |
| `main.py`                     | Pipeline orchestrator — wires all modules, contains no business logic       |

---

## 🔄 Execution Flow

1. **Startup:** `main.py` parses CLI args → loads `config.yaml` → validates with Pydantic
2. **Model load:** `Detector` loads YOLOv8n weights, generates ByteTrack config YAML, selects CUDA/CPU
3. **Frame loop** (per frame):
   - Read frame from webcam/video
   - `Detector.detect_and_track()` → YOLOv8 inference + ByteTrack → `DetectionResult`
   - `TrackManager.update()` → append centre-points to per-ID deques → return trajectories
   - `draw_detections()` → bounding boxes + label pills (ID, class, confidence)
   - `draw_trajectories()` → fading polylines (oldest=dim → newest=bright)
   - `draw_hud()` → semi-transparent panel with FPS + object count
   - Save to output video file
   - If streaming enabled: `FrameStreamer.send_frame()` → JPEG encode → fragment → UDP send
4. **Shutdown:** Release capture, finalize video, close streamer socket, destroy windows

---

## 📡 UDP Streaming Protocol

### Packet Format (24-byte header)

```
┌────────────────────────────────────────────────────────────┐
│ frame_id     (4B, uint32)  — monotonic frame counter      │
│ timestamp    (8B, float64) — server capture time           │
│ total_chunks (2B, uint16)  — chunks in this frame         │
│ chunk_idx    (2B, uint16)  — zero-based chunk index       │
│ total_size   (4B, uint32)  — full JPEG payload size       │
│ object_count (2B, uint16)  — tracked objects (metadata)   │
│ reserved     (2B, uint16)  — future use                   │
├────────────────────────────────────────────────────────────┤
│ payload      (up to 1400 bytes of JPEG data)              │
└────────────────────────────────────────────────────────────┘
```

### Why Application-Level Fragmentation?

UDP datagrams above the network MTU (~1500 bytes) are fragmented by the OS. If **any** fragment is lost, the **entire** datagram is silently dropped. By fragmenting at 1400 bytes ourselves, each chunk is a self-contained UDP packet — we get fine-grained loss control instead of all-or-nothing.

### Packet Loss Handling

| Scenario              | Behavior                                                  |
| --------------------- | --------------------------------------------------------- |
| Chunk lost            | Incomplete frame dropped; last good frame stays on screen |
| All chunks lost       | Client times out, waits for next frame                    |
| Out-of-order delivery | Chunks buffered by index, reassembled correctly           |
| Duplicate packets     | Same chunk_idx overwrites — idempotent                   |
| Client not running    | Server sends silently (UDP fire-and-forget)               |

### Client Display

The client window shows the streamed video with its own HUD:

- **FPS** — client-side receive rate
- **Latency** — network delay in milliseconds
- **Objects** — tracked object count from server metadata

---

## 🧪 Design Decisions

| Decision                                                     | Rationale                                                                                   |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| **Native ByteTrack** via `model.track(persist=True)` | Keeps tracking in Ultralytics' optimized C++/CUDA path — faster than Python-side tracker   |
| **Dynamic tracker YAML generation**                    | Single source of truth in`config.yaml` — user never touches internal Ultralytics configs |
| **Custom OpenCV drawing** (not `supervision`)        | Full control over styling; zero extra dependency; easier to customize                       |
| **Pydantic config validation**                         | Type-safe, fail-fast at startup; sensible defaults for zero-config first run                |
| **Trajectory via `deque(maxlen=N)`**                 | O(1) append/pop, bounded memory, auto-prunes oldest points                                  |
| **EMA FPS counter** (α=0.1)                           | Stable readout without jitter from single slow frames                                       |
| **Shared `packet.py`**                               | Server + client use identical protocol code — impossible to have mismatch                  |
| **Fire-and-forget UDP sends**                          | Non-blocking; if client is down, pipeline doesn't stall                                     |

---

## 📦 Dependencies

```
ultralytics>=8.2.0    # YOLOv8 + ByteTrack + torch + OpenCV
pydantic>=2.0.0       # Config validation
pyyaml>=6.0           # Config parsing
lap>=0.4.0            # Linear assignment (tracking)
```

All dependencies are installed via:

```bash
pip install -r requirements.txt
```

---

## 📄 License

This project was developed as a technical assessment submission.
