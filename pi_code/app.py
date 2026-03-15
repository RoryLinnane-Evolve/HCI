import cv2
import numpy as np
import time
import os
import threading
import urllib.request
from dotenv import load_dotenv

from config import HCIConfig
from ai_face_recogniser import is_known_face
from hardware import Door, Speaker

load_dotenv()

config = HCIConfig()
door = Door(config)
speaker = Speaker(config)
# Load the face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

SAVE_DIR = os.getenv("FACE_SAVE_DIR", "faces")
os.makedirs(SAVE_DIR, exist_ok=True)

def _save_face(face_image, timestamp):
    filename = os.path.join(SAVE_DIR, f"face_{timestamp:.3f}.jpg")
    cv2.imwrite(filename, face_image)
    print(f"Saved {filename}")


def on_face_detected(face_image):
    if not is_known_face(face_image):
        print("Face detected but not recognised.")
        return
    print("Known face recognised!")
    door.open_door()
    speaker.play_sound()
    #timestamp = time.time()
    #threading.Thread(target=_save_face, args=(face_image.copy(), timestamp), daemon=True).start()


def mjpeg_frames(url):
    """Generator that yields decoded BGR frames from an MJPEG stream."""
    stream = urllib.request.urlopen(url, timeout=10)
    buf = b""
    connected = False
    while True:
        chunk = stream.read(4096)
        if not chunk:
            break
        buf += chunk
        while True:
            start = buf.find(b'\xff\xd8')  # JPEG start
            end = buf.find(b'\xff\xd9')    # JPEG end
            if start == -1:
                buf = b""
                break
            if end == -1 or end <= start:
                buf = buf[start:]  # trim garbage before the start marker
                break
            jpg = buf[start:end + 2]
            buf = buf[end + 2:]
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                if not connected:
                    print("Stream connected. Watching for faces...")
                    connected = True
                yield frame


FACE_DWELL_TIME = 1.5  # seconds face must be present before saving

def capture_thread():
    last_face_time = 0.0
    face_first_seen = None

    while True:
        print(f"Connecting to {config.stream_url} ...")
        try:
            for frame in mjpeg_frames(config.stream_url):
                small = cv2.resize(frame, (480, 480))
                scale_x = frame.shape[1] / 480
                scale_y = frame.shape[0] / 480
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

                print(f"Frame shape: {frame.shape}, Faces: {len(faces)}")

                if len(faces) == 0:
                    face_first_seen = None
                    continue

                now = time.time()
                if face_first_seen is None:
                    face_first_seen = now

                if now - face_first_seen >= FACE_DWELL_TIME and now - last_face_time >= config.face_cooldown:
                    last_face_time = now
                    face_first_seen = None
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                    x = int(x * scale_x)
                    y = int(y * scale_y)
                    w = int(w * scale_x)
                    h = int(h * scale_y)

                    # Add padding and enforce 3:4 portrait aspect ratio
                    pad = int(max(w, h) * 0.4)
                    cx, cy = x + w // 2, y + h // 2
                    half_w = max(w, h * 3 // 4) // 2 + pad
                    half_h = max(h, w * 4 // 3) // 2 + pad
                    x1 = max(cx - half_w, 0)
                    y1 = max(cy - half_h, 0)
                    x2 = min(cx + half_w, frame.shape[1])
                    y2 = min(cy + half_h, frame.shape[0])
                    face_image = frame[y1:y2, x1:x2]
                    on_face_detected(face_image)

            print("Stream ended, reconnecting in 2s...")
        except Exception as e:
            print(f"Stream error: {e}, reconnecting in 2s...")
        time.sleep(2)


def main():
    t = threading.Thread(target=capture_thread, daemon=True)
    t.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
