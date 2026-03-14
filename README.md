# HCI Project

Face detection system using an ESP32-CAM and a Raspberry Pi.

## Structure

- `CameraWebServer/` — Arduino sketch for the ESP32-CAM, streams MJPEG video over HTTP
- `pi_code/` — Python script that reads the stream, detects faces, and triggers a callback

## Setup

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
STREAM_URL=http://<esp32-ip>:<port>/stream
FACE_COOLDOWN=2.0
```

Run:
```bash
python app.py
```

Press `q` to quit.
