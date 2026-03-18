# AI Facial Recognition Door Opener

A door access system that uses an ESP32-CAM and a Raspberry Pi to identify authorised people and trigger a door and speaker. The camera streams MJPEG video over WiFi; the Pi decodes the stream, runs face detection, and — once a known face has been present for a configurable dwell period — unlocks the door and plays a sound.

## How it works

1. The ESP32-CAM continuously streams MJPEG video over HTTP.
2. The Pi reads the stream frame by frame and runs Haar cascade face detection to find faces cheaply.
3. Once a face is detected and held in frame for the dwell period (default 1.5s), the full frame is passed to the AI face recogniser.
4. The recogniser uses `dlib`-backed 128-dimension face encodings to compare the detected face against enrolled faces.
5. If the face matches, the door opens and a sound plays.

---

## Project structure

```
HCI/
├── CameraWebServer/          Arduino sketch — ESP32-CAM MJPEG stream server
└── pi_code/
    ├── app.py                Entry point
    ├── config.py             Environment-based configuration
    ├── camera/
    │   ├── stream.py         MjpegStream — decodes MJPEG over HTTP
    │   └── detector.py       FaceDetector — Haar cascade detection, dwell timing, enrolment
    ├── ai_face_recogniser/
    │   ├── encoder.py        Encodes known face photos into encodings.pkl
    │   ├── recognizer.py     FaceRecogniser — loads encodings, compares faces
    │   └── recognize.py      Standalone CLI wrapper (subprocess interface)
    ├── hardware/
    │   ├── door.py           Door driver
    │   └── speaker.py        Speaker driver
    ├── tests/                Pytest test suite
    └── requirements.txt
```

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

### 1. Flash the ESP32-CAM

Open `CameraWebServer/CameraWebServer.ino` in the Arduino IDE, set your WiFi SSID and password, then flash to the board. Once running, note the IP address printed to serial — you will need it for `STREAM_URL`.

### 2. Set up the Pi

```bash
cd pi_code
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create `pi_code/.env` with your settings:

```
STREAM_URL=http://<esp32-ip>:81/stream
FACE_COOLDOWN=3.0
FACE_DWELL_TIME=1.5
KNOWN_FACES_DIR=ai_face_recogniser/known_faces
ENCODINGS_PATH=ai_face_recogniser/encodings.pkl
FACE_MATCH_TOLERANCE=0.6
```

### 3. Enrol a face

Run the enrolment mode — it connects to the camera, waits for a face to hold still for the dwell period, saves a photo, and encodes it automatically:

```bash
python app.py --add-face
```

To enrol additional people, run the command again. Each run captures and encodes one face. You can also manually drop photos into `ai_face_recogniser/known_faces/` and delete `encodings.pkl` to force a re-encode on next run.

**Privacy:** `known_faces/` and `encodings.pkl` contain biometric face data and are gitignored. Never commit them.

---

## Running

```bash
cd pi_code
python app.py
```

Press `Ctrl+C` to stop.

---

## Configuration

All settings are read from environment variables (or `.env`). Defaults are shown below.

| Variable | Default | Description |
|---|---|---|
| `STREAM_URL` | `http://192.168.1.100:8000/stream` | MJPEG stream URL from the ESP32-CAM |
| `FACE_COOLDOWN` | `2.0` | Minimum seconds between recognition triggers |
| `FACE_DWELL_TIME` | `1.5` | Seconds a face must be present before recognition runs |
| `FACE_MATCH_TOLERANCE` | `0.6` | Recognition strictness — lower is stricter, higher is more lenient |
| `KNOWN_FACES_DIR` | `ai_face_recogniser/known_faces` | Directory containing enrolled face photos |
| `ENCODINGS_PATH` | `ai_face_recogniser/encodings.pkl` | Path to the generated encodings file |

---

## Tests

```bash
cd pi_code
pytest
```

The test suite covers configuration, stream parsing, face detection logic, face recognition, hardware drivers, and application wiring. Tests that run real face recognition inference (recogniser and detector tests) are slower — to run only the fast tests:

```bash
pytest tests/test_config.py tests/test_stream.py tests/test_hardware.py tests/test_app.py -v
```

Test fixtures use public-domain face images committed to `tests/fixtures/`. Encodings for the fixtures are generated automatically at test time and are gitignored.

---

## Troubleshooting

**`dlib` fails to install:**
Ensure CMake and a C++ compiler are present (`cmake --version`, `g++ --version`). On Python 3.12+, try:
```bash
pip install dlib --no-binary dlib
```
or use Python 3.11.

**Face not recognised:**
- Re-enrol with more varied photos (different lighting, angles, distances).
- Raise `FACE_MATCH_TOLERANCE` slightly (e.g. `0.65`) to make matching more lenient.

**`encodings.pkl` is corrupt or stale:**
```bash
rm pi_code/ai_face_recogniser/encodings.pkl
python app.py
```
Encodings are regenerated automatically from `known_faces/` on the next run.

**Stream does not connect:**
- Confirm the ESP32-CAM is on the same network and the IP in `STREAM_URL` is correct.
- Check the serial monitor in the Arduino IDE for the board's assigned IP.
