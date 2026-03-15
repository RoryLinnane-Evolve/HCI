# HCI Project

Face detection and recognition system using an ESP32-CAM and a Raspberry Pi. When a known face has been present for 1.5 seconds, the door opens and a sound plays.

## Structure

- `CameraWebServer/` — Arduino sketch for the ESP32-CAM, streams MJPEG video over HTTP
- `pi_code/` — Python package that reads the stream, detects faces, runs AI recognition, and triggers hardware
  - `ai_face_recogniser/` — Face encoding and recognition module using `face_recognition`
  - `hardware/` — Door and speaker drivers
  - `tests/` — Unified test suite

---

## Setup

### Prerequisites

- Python 3.8–3.11
- CMake and a C++ compiler (required to build `dlib`)

**Ubuntu / Debian:**
```bash
sudo apt-get install cmake build-essential
```

**macOS:**
```bash
brew install cmake
```

### ESP32-CAM

Open `CameraWebServer/CameraWebServer.ino` in the Arduino IDE, configure your WiFi credentials, and flash to the board.

### Pi / Host machine

```bash
cd pi_code
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create `pi_code/.env`:
```
STREAM_URL=http://<esp32-ip>/stream
FACE_COOLDOWN=2.0
```

### Enrolling your face

1. Create `pi_code/ai_face_recogniser/known_faces/` and add 3–10 clear photos of your face (`.jpg` or `.png`). Each photo should contain exactly one forward-facing, well-lit face.

2. Enrollment happens automatically on first run — `encodings.pkl` is generated from your photos. Re-enrol by deleting `encodings.pkl` and restarting.

> **Privacy:** `known_faces/` and `encodings.pkl` contain biometric data and are gitignored. Never commit them.

---

## Running

```bash
cd pi_code
python app.py
```

Press `Ctrl+C` to quit.

---

## Running Tests

```bash
cd pi_code
pytest
```

Tests use public-domain fixture images in `tests/fixtures/`. A fixture `encodings.pkl` is generated automatically — no personal photos needed.

| File | Description |
|------|-------------|
| `tests/fixtures/person_a_1.jpg` | Enrolled test face |
| `tests/fixtures/person_a_2.jpg` | Second photo of same person |
| `tests/fixtures/person_b.jpg` | A different person |

---

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `STREAM_URL` | `http://192.168.1.100:8000/stream` | MJPEG stream URL |
| `FACE_COOLDOWN` | `2.0` | Seconds between captures of the same face |
| `FACE_SAVE_DIR` | `faces` | Directory to save captured face images |

---

## Troubleshooting

**`dlib` build fails:**
- Ensure CMake is installed: `cmake --version`
- Python 3.12+: try `pip install dlib --no-binary dlib` or switch to Python 3.11

**`encodings.pkl` is corrupt:**
```bash
rm pi_code/ai_face_recogniser/encodings.pkl
python app.py
```

**Face not recognised:**
- Add more varied photos to `known_faces/` (different lighting, angles) and re-enrol
- Adjust `FACE_MATCH_TOLERANCE` in `ai_face_recogniser/__init__.py` (default `0.6`; lower = stricter)
