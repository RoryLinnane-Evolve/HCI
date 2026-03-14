import cv2
import numpy as np
import time
import os
import threading
import urllib.request
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

STREAM_URL = os.getenv("STREAM_URL", "http://172.20.10.5/stream")
FACE_COOLDOWN = float(os.getenv("FACE_COOLDOWN", "2.0"))

# Load the face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

latest_frame = None
frame_lock = threading.Lock()


def on_face_detected(face_image):
    # Does stuff
    pass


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
        start = buf.find(b'\xff\xd8')  # JPEG start
        end = buf.find(b'\xff\xd9')    # JPEG end
        if start != -1 and end != -1 and end > start:
            jpg = buf[start:end + 2]
            buf = buf[end + 2:]
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                if not connected:
                    print("Stream connected. Watching for faces...")
                    connected = True
                yield frame


def capture_thread():
    global latest_frame
    last_face_time = 0.0

    while True:
        print(f"Connecting to {STREAM_URL} ...")
        try:
            for frame in mjpeg_frames(STREAM_URL):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                with frame_lock:
                    latest_frame = frame.copy()

                if len(faces) > 0:
                    now = time.time()
                    if now - last_face_time >= FACE_COOLDOWN:
                        last_face_time = now
                        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                        face_image = frame[y:y + h, x:x + w]
                        on_face_detected(face_image)

            print("Stream ended, reconnecting in 2s...")
        except Exception as e:
            print(f"Stream error: {e}, reconnecting in 2s...")
        time.sleep(2)


def main():
    t = threading.Thread(target=capture_thread, daemon=True)
    t.start()

    cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
    frame_count = 0

    while True:
        with frame_lock:
            frame = latest_frame

        if frame is not None:
            cv2.imshow("Camera Feed", frame)
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Display: {frame_count} frames shown")

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
