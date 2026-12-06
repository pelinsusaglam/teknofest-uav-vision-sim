# Teknofest UAV Vision Simulation (Server–Client)

A modular FastAPI and computer-vision simulation environment built for **Teknofest AI in Transportation (*Ulaşımda Yapay Zeka*)**. It emulates the competition's frame-streaming server and autonomous UAV client pipeline: serving aerial imagery with GPS health telemetry, running object detection, evaluating landing zone occupancy, and estimating frame-to-frame camera translation via visual odometry.

---

## Features

- **FastAPI Simulation Server (`app/server.py`)**: Serves sequential aerial frames over HTTP, simulates GPS health status (`0` = GPS-denied, `1` = healthy) with reference telemetry, records client predictions, and provides interactive OpenAPI docs at `/docs`.
- **Landing Zone Safety Evaluation (`app/vision.py`)**: Implements competition rules to classify detected vehicles/pedestrians (`-1`), clear landing pads (`1`), and occupied/unsafe landing pads (`0`) using bounding-box containment checks.
- **Visual Translation Estimation (`app/vision.py`)**: Estimates normalized `(translation_x, translation_y)` displacement between consecutive frames using OpenCV ORB keypoint matching and median filtering.
- **YOLO + Demo Mode Support (`app/client.py`)**: Loads Ultralytics YOLO weights once at startup for low-latency inference, with a built-in `--mock` detector so the full pipeline runs out of the box without private model weights.
- **Typed Schemas & Automated Tests (`app/schemas.py`, `tests/`)**: Validated with Pydantic v2 models and covered by unit and end-to-end integration tests with `pytest`.

---

## Architecture

```mermaid
sequenceDiagram
    participant Client as UAV Vision Client
    participant Server as FastAPI Simulation Server
    participant Vision as Vision Pipeline (YOLO + ORB)

    Client->>Server: GET /api/v1/frames/next
    Server-->>Client: Frame metadata (frame_id, image_url, health_status)
    Client->>Server: GET /static/images/{image_name}
    Server-->>Client: JPEG/PNG frame bytes
    Client->>Vision: Detect objects + evaluate landing zones + estimate translation
    Vision-->>Client: DetectedObject[] & TranslationEstimate
    Client->>Server: POST /api/v1/predictions
    Server-->>Client: 201 Created (PredictionAck)
```

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── client.py        # SimulationClient & CLI entrypoint
│   ├── config.py        # Environment-based Settings
│   ├── schemas.py       # Pydantic v2 API contracts
│   ├── server.py        # FastAPI application & endpoints
│   └── vision.py        # YOLO/Mock detectors, landing rules, ORB translation
├── static/
│   └── images/          # Sample aerial frames (00000001.jpg - 00000013.jpg)
├── tests/
│   ├── test_api.py      # Server pagination & client-server roundtrip tests
│   └── test_vision.py   # Landing safety & translation estimation unit tests
├── client.py            # Root CLI launcher for the client
├── server.py            # Root launcher for the server
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Getting Started

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the simulation server

```bash
python3 server.py
```

The server listens on `http://127.0.0.1:8000` by default. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 3. Run the vision client

Run in **demo mode** (uses `SimulatedObjectDetector`, no `.pt` weights required):

```bash
python3 client.py --mock --max-frames 5 --interval 0.5
```

Or run with your trained **YOLO weights**:

```bash
python3 client.py --model path/to/best.pt
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns server status, available frame count, cursor index, and recorded predictions |
| `GET` | `/api/v1/frames/next` | Returns the next frame's metadata, static image URL, and simulated GPS health telemetry |
| `POST` | `/api/v1/predictions` | Validates and stores object detections and translation estimates for a frame |
| `GET` | `/api/v1/predictions` | Lists all predictions recorded during the current simulation session |
| `POST` | `/api/v1/reset` | Resets the frame cursor and clears stored predictions |

---

## Landing Zone Classification Rules

| Class ID | Meaning | `landing_status` | Rule |
| :--- | :--- | :--- | :--- |
| `0`, `1` | Vehicle / Pedestrian | `"-1"` | Not a landing zone |
| `2`, `3` | Landing Pad (UAP / UAI) | `"1"` | Clear — no other bounding box is contained inside |
| `2`, `3` | Landing Pad (UAP / UAI) | `"0"` | Occupied — another detected object lies inside the pad |

---

## Configuration

All settings can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SIM_HOST` | `127.0.0.1` | Server bind host |
| `SIM_PORT` | `8000` | Server bind port |
| `SIM_IMAGES_DIR` | `static/images` | Directory containing sequential simulation frames |
| `SIM_LOOP_FRAMES` | `true` | Wrap around to the first frame after reaching the end |
| `SIM_MODEL_PATH` | `None` | Default path to YOLO `.pt` weights |
| `SIM_REQUEST_TIMEOUT` | `10.0` | HTTP client timeout in seconds |
| `SIM_POLL_INTERVAL` | `1.0` | Delay in seconds between frames in client loop |
| `SIM_USER_ID` | `team-client-1` | Client identifier attached to prediction payloads |

---

## Running Tests

```bash
python3 -m pytest
```

---

## License

This project is licensed under the [MIT License](LICENSE).
