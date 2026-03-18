# AI Facial Recognition Door Opener

A door access system that uses an ESP32-CAM and a Raspberry Pi to identify authorised people and trigger a door and speaker. The camera streams MJPEG video over WiFi; the Pi decodes the stream, runs face detection, and — once a known face has been present for a configurable dwell period — sends a serial command to an Arduino that actuates the door servo, plays a beep, and flashes a green LED.

## How it works

1. The ESP32-CAM continuously streams MJPEG video over HTTP.
2. The Pi reads the stream frame by frame and runs Haar cascade face detection to find faces cheaply.
3. Once a face is detected and held in frame for the dwell period (default 1.5 s), the full frame is passed to the AI face recogniser.
4. The recogniser uses `dlib`-backed 128-dimension face encodings to compare the detected face against enrolled faces.
5. If the face matches, the Pi sends `ACTIVATE` over USB serial to the Arduino hardware board.
6. The Arduino turns the green LED on, plays a 1500 Hz beep, sweeps the servo (door latch), then returns to the red LED idle state.

---

## Project structure

```
HCI/
├── CameraWebServer/          Arduino sketch — ESP32-CAM MJPEG stream server
├── HardwareBoard/
│   └── HardwareBoard.ino     Arduino sketch — door servo, LEDs, speaker controller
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
    ├── tests/                Pytest test suite
    └── requirements.txt
```

---

## Hardware

| Component | Role |
|---|---|
| ESP32-CAM | Streams MJPEG video over WiFi |
| Raspberry Pi | Runs face detection and recognition, sends serial commands |
| Arduino (HardwareBoard) | Controls door servo, red/green LEDs, and speaker |

**Arduino pin mapping (HardwareBoard):**

| Pin | Component |
|---|---|
| 4 | Green LED |
| 8 | Red LED |
| 10 | Speaker (tone) |
| 13 | Servo (door latch) |

The Pi communicates with the Arduino over USB serial at 9600 baud. When a known face is recognised, the Pi sends `ACTIVATE\n`. The Arduino then: switches to green LED, beeps at 1500 Hz, sweeps the servo from 0° to 90° and back, then returns to the red LED idle state.

---

## Setup

### Prerequisites

- Python 3.8–3.12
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

### 2. Flash the hardware board

Open `HardwareBoard/HardwareBoard/HardwareBoard.ino` in the Arduino IDE and flash it to the Arduino. Once flashed, connect the Arduino to the Raspberry Pi via USB. It will appear as `/dev/ttyACM0` (or similar). No configuration is required — it listens for `ACTIVATE` commands over serial at 9600 baud.

### 3. Set up the Pi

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

### 4. Enrol a face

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

**Arduino not responding:**
- Confirm the Arduino is connected via USB and the correct serial port is used (`/dev/ttyACM0` on Linux, `COM*` on Windows).
- Check the Arduino IDE serial monitor to verify it is receiving commands.
